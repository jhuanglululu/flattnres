"""The baseline trunk: a standard pre-norm transformer.

Blocks alternate attn, mlp, attn, ... and each adds its output to a single residual
stream: ``x = x + block(norm(x))``. Every block is on the critical path, so the
sequential depth equals the number of blocks.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig
from .layers import CausalSelfAttention, KVCache, RMSNorm, Rope, RotaryEmbedding, SwiGLU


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

    def new_caches(self, batch: int, max_len: int) -> list[KVCache | None]:
        """Decode state for ``max_len`` positions: a KV cache per attention block, None per MLP."""
        w = self.final_norm.weight
        cfg = self.cfg
        return [
            KVCache(batch, cfg.n_heads, max_len, cfg.head_dim, w.device, w.dtype)
            if kind == "attn"
            else None
            for kind in cfg.layer_kinds
        ]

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
        x = residual_stack(x, self.norms, self.blocks, self.rope(pos), caches, pos)
        return self.final_norm(x)


def residual_stack(
    x: torch.Tensor,
    norms: nn.ModuleList,
    blocks: nn.ModuleList,
    rope: Rope,
    caches: list[KVCache | None] | None,
    pos: torch.Tensor,
) -> torch.Tensor:
    """``x = x + block(norm(x))`` for each block in turn; ``caches[i]`` belongs to block i.
    Also the wide stem of a hybrid flat trunk (flat.py)."""
    for i, (norm, block) in enumerate(zip(norms, blocks, strict=True)):
        if isinstance(block, CausalSelfAttention):
            x = x + block(norm(x), rope, None if caches is None else caches[i], pos)
        else:
            x = x + block(norm(x))
    return x
