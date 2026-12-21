"""A behavior-cloning policy: a causal transformer over the episode so far.

Token t is ``in_proj([normalize(obs_t), action_{t-1}])``; the trunk (baseline or flat, from
``model.build_trunk``) runs causally over the tokens; ``tanh(head(h_t))`` is action_t. All
three MuJoCo tasks have actions in [-1, 1], which tanh covers.

Acting in the simulator is incremental decoding: each control step feeds one token at its
position through the trunk's KV caches, so a step costs one decode step of the trunk.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..layers import INIT_STD, KVCache
from ..model import build_trunk


class Policy(nn.Module):
    """obs (B, T, obs_dim), prev_act (B, T, act_dim) -> actions (B, T, act_dim) in (-1, 1)."""

    obs_mean: torch.Tensor
    obs_std: torch.Tensor

    def __init__(self, cfg: ModelConfig, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        # Observation normalization, set from the training data and saved with the weights.
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.in_proj = nn.Linear(obs_dim + act_dim, cfg.d_model)
        self.trunk = build_trunk(cfg)
        self.head = nn.Linear(cfg.d_model, act_dim)
        for linear in (self.in_proj, self.head):
            nn.init.normal_(linear.weight, std=INIT_STD)
            nn.init.zeros_(linear.bias)

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std)

    def new_caches(self, batch: int, max_len: int) -> list[KVCache | None]:
        return self.trunk.new_caches(batch, max_len)

    def forward(
        self,
        obs: torch.Tensor,
        prev_act: torch.Tensor,
        caches: list[KVCache | None] | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Without ``caches``, the T steps are positions 0 .. T-1 of an episode. With
        ``caches``, they sit at ``pos`` (T,) after the cached steps."""
        obs = (obs - self.obs_mean) / self.obs_std
        x = self.in_proj(torch.cat([obs, prev_act], dim=-1))
        return torch.tanh(self.head(self.trunk(x, caches, pos)))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the real steps (``mask`` (B, T)) and all action dimensions."""
    err = F.mse_loss(pred.float(), target.float(), reduction="none").mean(-1)
    return torch.where(mask, err, 0.0).sum() / mask.sum()
