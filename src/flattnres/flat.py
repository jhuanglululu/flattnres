"""The flat trunk: sequential depth traded for parallel groups.

Each layer holds G parallel blocks of one kind (all attention or all MLP), stored as one
block with a leading group axis. Layers alternate attn, mlp, attn, ...

Run G blocks in parallel on the same input and they collapse into one wider block. To
prevent that, there is no residual stream. The trunk keeps a *pool*: the RMS-normalized
token input plus every block output so far, kept as separate entries. Each group has its
own learned *depth query* and reads its input as softmax attention over the pool (along
depth, separately at every position). The layer's G outputs are appended to the pool.
After the last layer, one more depth query reads the trunk's output from the pool.

Depth queries start at zero, so at initialization every read is the plain average of
the pool. All depth-query parameters are named ``depth_query`` (an optimizer excludes
them from weight decay).

Hybrid variants, set in ``ModelConfig`` (the defaults give the trunk above):

- ``group_schedule``: each layer has its own number of groups G, and the pool grows by
  that layer's G.
- ``stem_layers``: the first layers form a *stem*, a plain pre-norm residual stack as in
  baseline.py, with each layer one wide block holding its G groups' weights merged. The
  stem's output, RMS-normalized, is the pool's only initial entry, in place of the input.
  The remaining layers are flat layers as above.

Shapes: B batch, T sequence length, d d_model, G groups, P pool entries, f d_ff.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fast_decode
from .baseline import residual_stack
from .config import BlockKind, ModelConfig
from .layers import (
    INIT_STD,
    CausalSelfAttention,
    KVCache,
    RMSNorm,
    Rope,
    RotaryEmbedding,
    SwiGLU,
    causal_attention,
    rms_normalize,
)

DepthImpl = Literal["reference", "buffered"]
DEPTH_IMPLS: tuple[DepthImpl, ...] = ("reference", "buffered")


class DepthAttention(nn.Module):
    """G learned queries, each attending over the pool along depth.

    Reference implementation: scores ``q . pool / sqrt(d)``, softmax over the pool axis,
    weighted sum of pool entries. The pool entries are both keys and values.
    """

    def __init__(self, n_queries: int, d_model: int) -> None:
        super().__init__()
        self.depth_query = nn.Parameter(torch.zeros(n_queries, d_model))

    def forward(self, pool: torch.Tensor) -> torch.Tensor:
        """pool (B, T, P, d) -> one read per query (B, T, G, d)."""
        scores = torch.einsum("gd,btpd->btgp", self.depth_query, pool)
        weights = torch.softmax(scores / math.sqrt(pool.shape[-1]), dim=-1)
        return torch.einsum("btgp,btpd->btgd", weights, pool)


class GroupedAttention(nn.Module):
    """G independent causal self-attention blocks, (B, T, G, d) -> (B, T, G, d).

    Weights carry a leading group axis, and q/k/v are fused: ``w_qkv`` is (G, d, 3d). The
    attention itself treats the G groups as G * n_heads heads of one attention call.
    """

    def __init__(self, groups: int, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.head_dim = d_model // n_heads
        self.w_qkv = nn.Parameter(torch.empty(groups, d_model, 3 * d_model))
        self.w_out = nn.Parameter(torch.empty(groups, d_model, d_model))
        nn.init.normal_(self.w_qkv, std=INIT_STD)
        nn.init.normal_(self.w_out, std=INIT_STD)

    def forward(
        self,
        x: torch.Tensor,
        rope: Rope,
        cache: KVCache | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, G, d = x.shape
        q, k, v = torch.einsum("btgd,gde->btge", x, self.w_qkv).chunk(3, dim=-1)
        # (B, T, G, d) -> (B, T, G*d): group g owns heads g*n_heads .. (g+1)*n_heads - 1.
        q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
        out = causal_attention(q, k, v, self.head_dim, rope, cache, pos).view(B, T, G, d)
        return torch.einsum("btgd,gde->btge", out, self.w_out)


class GroupedSwiGLU(nn.Module):
    """G independent SwiGLU MLPs, (B, T, G, d) -> (B, T, G, d), with gate and up fused:
    ``w_gate_up`` is (G, d, 2f)."""

    def __init__(self, groups: int, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate_up = nn.Parameter(torch.empty(groups, d_model, 2 * d_ff))
        self.w_down = nn.Parameter(torch.empty(groups, d_ff, d_model))
        nn.init.normal_(self.w_gate_up, std=INIT_STD)
        nn.init.normal_(self.w_down, std=INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = torch.einsum("btgd,gdf->btgf", x, self.w_gate_up).chunk(2, dim=-1)
        return torch.einsum("btgf,gfd->btgd", F.silu(gate) * up, self.w_down)


class FlatLayer(nn.Module):
    """One homogeneous layer of G groups: each group reads its input from the pool, then
    the grouped block runs. pool (B, T, P, d) -> new entries (B, T, G, d)."""

    def __init__(self, kind: BlockKind, groups: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.read = DepthAttention(groups, cfg.d_model)
        self.norm = RMSNorm(cfg.d_model)  # one scale shared by the G groups
        self.block = (
            GroupedAttention(groups, cfg.d_model, cfg.n_heads)
            if kind == "attn"
            else GroupedSwiGLU(groups, cfg.d_model, cfg.d_ff)
        )

    def forward(
        self, pool: torch.Tensor, rope: Rope, cache: KVCache | None, pos: torch.Tensor
    ) -> torch.Tensor:
        return self.run_block(self.read(pool), rope, cache, pos)

    def run_block(
        self, x: torch.Tensor, rope: Rope, cache: KVCache | None, pos: torch.Tensor
    ) -> torch.Tensor:
        """The grouped block on the groups' read inputs x (B, T, G, d) -> (B, T, G, d)."""
        x = self.norm(x)
        if isinstance(self.block, GroupedAttention):
            return self.block(x, rope, cache, pos)
        return self.block(x)


class WideStem(nn.Module):
    """The first ``cfg.stem_layers`` layers as a plain pre-norm residual stack,
    (B, T, d) -> (B, T, d). Layer i is one block with its G groups' weights merged:
    attention with G * n_heads heads of ``head_dim``, or SwiGLU with G * d_ff hidden units.
    With no stem layers it is empty and returns its input."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        n = cfg.stem_layers
        layers = list(zip(cfg.layer_kinds[:n], cfg.layer_groups[:n], strict=True))
        self.norms = nn.ModuleList(RMSNorm(cfg.d_model) for _ in layers)
        self.blocks = nn.ModuleList(
            CausalSelfAttention(cfg.d_model, g * cfg.n_heads, cfg.head_dim)
            if kind == "attn"
            else SwiGLU(cfg.d_model, g * cfg.d_ff)
            for kind, g in layers
        )

    def forward(
        self, x: torch.Tensor, rope: Rope, caches: list[KVCache | None] | None, pos: torch.Tensor
    ) -> torch.Tensor:
        return residual_stack(x, self.norms, self.blocks, rope, caches, pos)


class FlatTrunk(nn.Module):
    """(B, T, d) -> (B, T, d). The output is RMS-normalized, ready for a task head.

    Depth attention mixes entries at the same position only, so incremental decoding
    needs no pool cache: the per-layer KV caches are the whole decode state.

    ``depth_impl`` picks how the pool is stored. ``"reference"`` is the forward below and
    is what training uses. ``"buffered"`` is an inference-only path with fixed shapes
    (``fast_decode.py``) that computes the same function with the same parameters. Set it
    at construction or later as ``trunk.depth_impl = ...``.
    """

    def __init__(self, cfg: ModelConfig, depth_impl: DepthImpl = "reference") -> None:
        super().__init__()
        if depth_impl not in DEPTH_IMPLS:
            raise ValueError(f"unknown depth_impl {depth_impl!r}; choose from {DEPTH_IMPLS}")
        self.depth_impl: DepthImpl = depth_impl
        if cfg.arch != "flat":
            raise ValueError(f"FlatTrunk needs arch='flat', got {cfg.arch!r}")
        self.cfg = cfg
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.stem = WideStem(cfg)
        s = cfg.stem_layers
        self.layers = nn.ModuleList(
            FlatLayer(kind, g, cfg)
            for kind, g in zip(cfg.layer_kinds[s:], cfg.layer_groups[s:], strict=True)
        )
        self.readout = DepthAttention(1, cfg.d_model)
        self.final_norm = RMSNorm(cfg.d_model)

    def new_caches(self, batch: int, max_len: int) -> list[KVCache | None]:
        """Decode state for ``max_len`` positions: a KV cache per attention layer (its G
        groups, or the stem block's merged heads, as G * n_heads heads), None per MLP
        layer."""
        w = self.final_norm.weight
        cfg = self.cfg
        return [
            KVCache(batch, g * cfg.n_heads, max_len, cfg.head_dim, w.device, w.dtype)
            if kind == "attn"
            else None
            for kind, g in zip(cfg.layer_kinds, cfg.layer_groups, strict=True)
        ]

    def split_caches(
        self, caches: list[KVCache | None] | None
    ) -> tuple[list[KVCache | None] | None, list[KVCache | None]]:
        """The stem's caches, and one cache (or None) per flat layer."""
        if caches is None:
            return None, [None] * len(self.layers)
        s = self.cfg.stem_layers
        return caches[:s], caches[s:]

    def forward(
        self,
        x: torch.Tensor,
        caches: list[KVCache | None] | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run ``x`` (B, T, d) at positions 0 .. T-1, or with ``caches`` at positions ``pos``
        (T,) after the cached ones."""
        if pos is None:
            pos = torch.arange(x.shape[1], device=x.device)
        if self.depth_impl == "buffered":
            return fast_decode.flat_forward(self, x, caches, pos)
        rope = self.rope(pos)
        stem_caches, layer_caches = self.split_caches(caches)
        x = self.stem(x, rope, stem_caches, pos)  # x itself when there is no stem
        pool = rms_normalize(x).unsqueeze(2)  # (B, T, 1, d): entry 0
        for layer, cache in zip(self.layers, layer_caches, strict=True):
            out = layer(pool, rope, cache, pos)
            # Entries are normalized once on append, so reads mix entries of equal scale.
            pool = torch.cat([pool, rms_normalize(out)], dim=2)  # P grows by the layer's G
        return self.final_norm(self.readout(pool).squeeze(2))
