"""The baseline trunk: a standard pre-norm transformer.

Blocks alternate attn, mlp, attn, ... and each adds its output to a single residual
stream: ``x = x + block(norm(x))``. Every block is on the critical path, so the
sequential depth equals the number of blocks.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig
from .layers import CausalSelfAttention, KVCache, RMSNorm, RotaryEmbedding, SwiGLU


class BaselineTrunk(nn.Module):
    """(B, T, d) -> (B, T, d). The output is RMS-normalized, ready for a task head."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.arch != "baseline":
            raise ValueError(f"BaselineTrunk needs arch='baseline', got {cfg.arch!r}")
        self.cfg = cfg
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.norms = nn.ModuleList(RMSNorm(cfg.d_model) for _ in cfg.layer_kinds)
        self.blocks = nn.ModuleList(
            CausalSelfAttention(cfg.d_model, cfg.n_heads)
            if kind == "attn"
            else SwiGLU(cfg.d_model, cfg.d_ff)
            for kind in cfg.layer_kinds
        )
        self.final_norm = RMSNorm(cfg.d_model)

    def new_caches(self) -> list[KVCache]:
        """Empty decode state: one KV cache per block (MLP blocks leave theirs empty)."""
        return [KVCache() for _ in self.blocks]

    def forward(self, x: torch.Tensor, caches: list[KVCache] | None = None) -> torch.Tensor:
        """Run positions ``x`` (B, T, d). With ``caches``, they continue the cached sequence."""
        start = 0 if caches is None else caches[0].seq_len
        rope = self.rope(start, x.shape[1])
        for i, (norm, block) in enumerate(zip(self.norms, self.blocks, strict=True)):
            if isinstance(block, CausalSelfAttention):
                x = x + block(norm(x), rope, None if caches is None else caches[i])
            else:
                x = x + block(norm(x))
        return self.final_norm(x)
