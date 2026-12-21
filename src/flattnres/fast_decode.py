"""Inference path "buffered": the pool in one fixed-size buffer, read with a mask.

The reference grows the pool with ``torch.cat``, so every layer's depth read has a
different pool size P. Eager MPS caches one compiled kernel graph per op and shape, and
once a decode step has more than about 8 distinct read shapes the cache thrashes: flat2,
flat3 and flat4 then decode 8-9x slower (measured on an M1 Pro, fp32).

Here the pool is allocated once with room for all 1 + n_blocks entries, and every read
attends over the whole buffer with the entries not yet written masked out, so all reads
have the same shapes. Entries are written in place, which autograd cannot differentiate
through: this path is for inference only.

Shapes: B batch, T sequence, G groups, P = 1 + n_blocks pool entries, d d_model.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from .layers import KVCache, rms_normalize

if TYPE_CHECKING:
    from .flat import FlatLayer, FlatTrunk


def masked_read(query: torch.Tensor, pool: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``DepthAttention`` over pool (B, T, P, d) with ``bias`` (P,): 0 for written entries,
    -inf for the rest. Returns (B, T, G, d)."""
    scores = torch.einsum("gd,btpd->btgp", query, pool) / math.sqrt(pool.shape[-1]) + bias
    return torch.einsum("btgp,btpd->btgd", torch.softmax(scores, dim=-1), pool)


def flat_forward(
    trunk: FlatTrunk, x: torch.Tensor, caches: list[KVCache | None] | None, pos: torch.Tensor
) -> torch.Tensor:
    """``FlatTrunk.forward`` with a fixed-size pool buffer. No gradients."""
    if torch.is_grad_enabled():
        raise RuntimeError("depth_impl='buffered' is inference only; run under torch.no_grad()")
    G, L = trunk.cfg.groups, trunk.cfg.n_layers
    P = 1 + G * L
    B, T, d = x.shape
    rope = trunk.rope(pos)
    # bias[i]: what read i (layer i, then the readout at i = L) may see, entries 0 .. iG.
    entry = torch.arange(P, device=x.device)
    n_written = 1 + G * torch.arange(L + 1, device=x.device)
    bias = torch.zeros(L + 1, P, device=x.device, dtype=x.dtype)
    bias = bias.masked_fill(entry[None, :] >= n_written[:, None], float("-inf"))

    pool = x.new_zeros(B, T, P, d)
    pool[:, :, 0] = rms_normalize(x)
    layers = cast("list[FlatLayer]", list(trunk.layers))
    for i, layer in enumerate(layers):
        read = masked_read(layer.read.depth_query, pool, bias[i])
        out = layer.run_block(read, rope, None if caches is None else caches[i], pos)
        pool[:, :, 1 + i * G : 1 + (i + 1) * G] = rms_normalize(out)
    final = masked_read(trunk.readout.depth_query, pool, bias[L]).squeeze(2)
    return trunk.final_norm(final)
