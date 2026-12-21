"""Fast training path "chunked": the pool as a list of chunks, with a hand-written backward.

The reference grows the pool with ``torch.cat`` every layer. Autograd then saves a
separate copy of the whole pool for every layer (activation memory quadratic in depth),
and the einsum backward reads the pool twice and writes two pool-sized partial
gradients that the engine then sums.

Here the pool is a list of chunks: the input entry (B, T, 1, d), then one (B, T, G, d)
chunk per layer. Each chunk is stored, and saved for backward, exactly once. A depth
read concatenates the chunks into a transient pool for its two matmuls and saves only
the chunks, the softmax weights and the query. Its backward produces each chunk's
gradient (value path and key path together) with one batched matmul:

    dA = dO pool^T,   dS = A * (dA - rowsum(A * dA))
    dq = sum over (B, T) of dS pool / sqrt(d)
    dc_j = [A_j ; dS_j / sqrt(d)]^T [dO ; q]

Shapes: B batch, T sequence, G queries, P pool entries, p_j entries in chunk j.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch

from .layers import KVCache, compute_dtype, rms_normalize

if TYPE_CHECKING:
    from .flat import FlatLayer, FlatTrunk


class ChunkedDepthAttention(torch.autograd.Function):
    """query (G, d), chunks (B, T, p_j, d) -> reads (B, T, G, d), equal to
    ``DepthAttention`` over ``torch.cat(chunks, dim=2)``.

    Matmuls run in the chunks' dtype; the softmax and its backward run in at least fp32.
    """

    @staticmethod
    def forward(ctx: Any, query: torch.Tensor, *chunks: torch.Tensor) -> torch.Tensor:
        dtype = chunks[0].dtype
        acc = torch.promote_types(dtype, torch.float32)
        scale = 1.0 / math.sqrt(query.shape[-1])
        pool = torch.cat(chunks, dim=2)  # transient (B, T, P, d)
        scores = pool @ query.to(dtype).t()  # (B, T, P, G)
        weights = torch.softmax(scores.to(acc) * scale, dim=2).transpose(2, 3).contiguous()
        ctx.save_for_backward(query, weights, *chunks)
        return weights.to(dtype) @ pool  # (B, T, G, d)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, ...]:
        query, weights, *chunks = ctx.saved_tensors
        dtype = chunks[0].dtype
        d_out = grads[0].to(dtype)  # (B, T, G, d)
        B, T, G, d = d_out.shape
        scale = 1.0 / math.sqrt(d)
        pool = torch.cat(chunks, dim=2)
        d_weights = (d_out @ pool.transpose(2, 3)).to(weights.dtype)  # (B, T, G, P)
        d_scores = weights * (d_weights - (d_weights * weights).sum(-1, keepdim=True))
        d_query = d_scores.to(dtype).permute(2, 0, 1, 3).reshape(G, -1) @ pool.reshape(-1, d)
        # Value path (weights^T d_out) and key path (d_scores^T query) in one matmul.
        lhs = torch.cat([weights, d_scores * scale], dim=2).transpose(2, 3).to(dtype)  # (B,T,P,2G)
        rhs = torch.cat([d_out, query.to(dtype).expand(B, T, G, d)], dim=2)  # (B, T, 2G, d)
        d_chunks, start = [], 0
        for chunk in chunks:
            d_chunks.append(lhs[:, :, start : start + chunk.shape[2]] @ rhs)
            start += chunk.shape[2]
        return ((d_query * scale).to(query.dtype), *d_chunks)


def depth_read(query: torch.Tensor, chunks: list[torch.Tensor]) -> torch.Tensor:
    out = ChunkedDepthAttention.apply(query, *chunks)
    assert isinstance(out, torch.Tensor)
    return out


def flat_forward(
    trunk: FlatTrunk, x: torch.Tensor, caches: list[KVCache] | None = None
) -> torch.Tensor:
    """``FlatTrunk.forward`` with the pool kept as chunks."""
    start = 0 if caches is None else caches[0].seq_len
    rope = trunk.rope(start, x.shape[1])
    # Under autocast the embedding is fp32; store every entry in the matmul dtype.
    dtype = compute_dtype(x)
    chunks = [rms_normalize(x).to(dtype).unsqueeze(2)]  # (B, T, 1, d): the input is entry 0
    for i, layer in enumerate(cast("list[FlatLayer]", list(trunk.layers))):
        read = depth_read(layer.read.depth_query, chunks)
        out = layer.run_block(read, rope, None if caches is None else caches[i])
        chunks.append(rms_normalize(out).to(dtype))
    return trunk.final_norm(depth_read(trunk.readout.depth_query, chunks).squeeze(2))
