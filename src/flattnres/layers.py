"""Standard transformer pieces shared by both trunks: RMSNorm, RoPE, causal multi-head
attention with a KV cache, and a SwiGLU MLP.

Shapes: B batch, T sequence length, d d_model, H heads, hd head_dim.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

INIT_STD = 0.02  # every matmul weight and the token embedding start as N(0, 0.02^2)
NORM_EPS = 1e-6

Rope = tuple[torch.Tensor, torch.Tensor]  # (cos, sin), each (T, hd)


def rms_normalize(x: torch.Tensor) -> torch.Tensor:
    """RMS-normalize the last dimension, without a learned scale."""
    return F.rms_norm(x, (x.shape[-1],), eps=NORM_EPS)


class RMSNorm(nn.Module):
    """RMS normalization over the last dimension with a learned per-channel scale."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match the weight to x: under autocast x is bf16/fp16 while the weight stays fp32,
        # and mixed dtypes fall back to an unfused kernel. A no-op in fp32.
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), eps=NORM_EPS)


class RotaryEmbedding(nn.Module):
    """Precomputed rotary-embedding angles for positions ``0 .. max_seq_len - 1``.

    Uses the split-half convention: channel ``i`` is rotated together with channel
    ``i + hd/2``.
    """

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        half = head_dim // 2
        inv_freq = theta ** (-torch.arange(half, dtype=torch.float32) / half)
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        angles = torch.cat([angles, angles], dim=-1)  # (max_seq_len, hd)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, pos: torch.Tensor) -> Rope:
        """(cos, sin) for the positions ``pos`` (T,)."""
        return self.cos[pos], self.sin[pos]


def apply_rope(x: torch.Tensor, rope: Rope) -> torch.Tensor:
    """Rotate ``x`` (..., T, hd) by the angles of its positions."""
    cos, sin = (t.to(x.dtype) for t in rope)
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


class KVCache:
    """Keys and values of one attention layer in fixed (B, H, max_len, hd) buffers.

    New positions are written at their index, so the buffers never change shape and one
    decode step has the same shapes as the next (what torch.compile and CUDA graphs need).
    Slots past the current position hold stale data; attention masks them out.
    """

    def __init__(
        self,
        batch: int,
        n_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (batch, n_heads, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        # Fixed addresses let CUDA graphs update the buffers in place.
        torch._dynamo.mark_static_address(self.k)
        torch._dynamo.mark_static_address(self.v)

    def update(
        self, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write k, v (B, H, T, hd) at positions ``pos`` (T,); return the whole buffers."""
        self.k.index_copy_(2, pos, k.to(self.k.dtype))
        self.v.index_copy_(2, pos, v.to(self.v.dtype))
        return self.k, self.v


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim: int,
    rope: Rope,
    cache: KVCache | None = None,
    pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal multi-head self-attention with RoPE, on already-projected q, k, v.

    q, k, v: (B, T, n_heads * hd). Returns (B, T, n_heads * hd). Without a cache the T
    positions are 0 .. T-1. With a cache, they are ``pos`` (T,) and also attend to every
    earlier position in the cache.
    """
    B, T, width = q.shape

    def split_heads(t: torch.Tensor) -> torch.Tensor:  # (B, T, H*hd) -> (B, H, T, hd)
        return t.reshape(B, T, -1, head_dim).transpose(1, 2)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)
    q, k = apply_rope(q, rope), apply_rope(k, rope)
    if cache is None:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        assert pos is not None, "decoding with a cache needs the positions"
        k, v = cache.update(k, v, pos)
        key_pos = torch.arange(k.shape[2], device=q.device)
        mask = key_pos[None, :] <= pos[:, None]  # (T, max_len): query at pos sees keys <= pos
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(1, 2).reshape(B, T, width)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, (B, T, d) -> (B, T, d), with q/k/v fused in one
    projection."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.qkv.weight, std=INIT_STD)
        nn.init.normal_(self.out.weight, std=INIT_STD)

    def forward(
        self,
        x: torch.Tensor,
        rope: Rope,
        cache: KVCache | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.out(causal_attention(q, k, v, self.head_dim, rope, cache, pos))


class SwiGLU(nn.Module):
    """SwiGLU MLP, (..., d) -> (..., d): ``down(silu(gate(x)) * up(x))`` with gate and up
    fused in one projection."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)
        nn.init.normal_(self.gate_up.weight, std=INIT_STD)
        nn.init.normal_(self.down.weight, std=INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


def compute_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype matmuls on ``x`` run in: the autocast dtype if autocast is on, else x's."""
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype
