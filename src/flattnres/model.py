"""Task models built around a trunk.

A trunk maps (B, T, d) -> (B, T, d) and knows nothing about the task. A task model adds
an input projection in front and an output head behind it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baseline import BaselineTrunk
from .config import ModelConfig
from .flat import FlatTrunk
from .layers import INIT_STD, KVCache

Trunk = BaselineTrunk | FlatTrunk


def build_trunk(cfg: ModelConfig) -> Trunk:
    """The trunk named by ``cfg.arch``."""
    if cfg.arch == "baseline":
        return BaselineTrunk(cfg)
    return FlatTrunk(cfg)


class LanguageModel(nn.Module):
    """Token embedding -> trunk -> LM head, with the head tied to the embedding table.

    tokens (B, T) int -> logits (B, T, vocab_size).
    """

    def __init__(self, cfg: ModelConfig, vocab_size: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, std=INIT_STD)
        self.trunk = build_trunk(cfg)

    def new_caches(self) -> list[KVCache]:
        return self.trunk.new_caches()

    def forward(self, tokens: torch.Tensor, caches: list[KVCache] | None = None) -> torch.Tensor:
        """With ``caches``, ``tokens`` continue the cached sequence and the caches grow."""
        h = self.trunk(self.embed(tokens), caches)
        return F.linear(h, self.embed.weight)
