"""Inference path "buffered": the pool in one fixed-size buffer, read with a mask.

The reference grows the pool with ``torch.cat``, so every layer's depth read has a
different pool size P. Eager MPS caches one compiled kernel graph per op and shape, and
once a decode step has more than about 8 distinct read shapes the cache thrashes: flat2,
flat3 and flat4 then decode 8-9x slower (measured on an M1 Pro, fp32).

Here the pool is allocated once with room for all its entries (entry 0, then the G
outputs of every flat layer), and every read attends over the whole buffer with the
entries not yet written masked out, so all reads have the same shapes. Entries are
written in place, which autograd cannot differentiate through: this path is for
inference only. A stem (see flat.py) runs as in the reference.

The blocks still have one shape per group count G. A group schedule with three or more
distinct G (flat-grow: 1, 2, 4, 5) thrashes the same cache: eager MPS decode is ~8x
slower than flat3, while on CPU the two are equally fast (M1 Pro, fp32). Schedules with
two distinct G are unaffected.

Shapes: B batch, T sequence, G groups, P pool entries, d d_model.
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
    groups = trunk.cfg.layer_groups[trunk.cfg.stem_layers :]  # G of each flat layer
    # Read i (flat layer i, then the readout) sees entries 0 .. n_written[i] - 1.
    n_written = [1 + sum(groups[:i]) for i in range(len(groups) + 1)]
    P = n_written[-1]
    B, T, d = x.shape
    rope = trunk.rope(pos)
    entry = torch.arange(P, device=x.device)
    unwritten = entry[None, :] >= torch.tensor(n_written, device=x.device)[:, None]
    bias = torch.zeros(len(n_written), P, device=x.device, dtype=x.dtype)
    bias = bias.masked_fill(unwritten, float("-inf"))

    stem_caches, layer_caches = trunk.split_caches(caches)
    pool = x.new_zeros(B, T, P, d)
    pool[:, :, 0] = rms_normalize(trunk.stem(x, rope, stem_caches, pos))
    layers = cast("list[FlatLayer]", list(trunk.layers))
    for i, (layer, cache) in enumerate(zip(layers, layer_caches, strict=True)):
        read = masked_read(layer.read.depth_query, pool, bias[i])
        out = layer.run_block(read, rope, cache, pos)
        pool[:, :, n_written[i] : n_written[i + 1]] = rms_normalize(out)
    final = masked_read(trunk.readout.depth_query, pool, bias[-1]).squeeze(2)
    return trunk.final_norm(final)
