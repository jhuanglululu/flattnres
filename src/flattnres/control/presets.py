"""Policy trunk shapes and training recipes for the control experiment.

    uv run python -m flattnres.control.presets      # parameter count of every policy preset

Small trunks (d_model 256, head_dim 64, d_ff = 2.875 d), the size where a batch-1 decode
step is bound by kernel launches rather than arithmetic:

- ``baseline``: 24 blocks (12 attn + 12 mlp), sequential depth 24.
- ``flat3`` / ``flat6``: the same 24 blocks as 8 x 3 / 4 x 6 parallel groups, depth 8 / 4.
- ``wide-8`` / ``wide-4``: plain baselines with flat3's / flat6's sequential depth and the
  same parameter count, spent on width (head_dim stays 64). d_model is the multiple of 64
  nearest the width where d_ff / d_model stays near 2.875; d_ff (a multiple of 32) then brings
  the trunk within 0.2% of the baseline's.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import ModelConfig
from .data import ENVS
from .policy import Policy

MAX_EPISODE_LEN = 1000  # every MuJoCo locomotion task here ends by 1000 steps
MAX_SEQ_LEN = 1024


def _baseline(n_blocks: int, d_model: int = 256, d_ff: int = 736) -> ModelConfig:
    return ModelConfig(
        "baseline", d_model, d_model // 64, d_ff, n_layers=n_blocks, max_seq_len=MAX_SEQ_LEN
    )


def _flat(groups: int) -> ModelConfig:
    return ModelConfig(
        "flat", 256, 4, 736, n_layers=24 // groups, groups=groups, max_seq_len=MAX_SEQ_LEN
    )


MODELS: dict[str, ModelConfig] = {
    "baseline": _baseline(24),
    "flat3": _flat(3),
    "flat6": _flat(6),
    "wide-8": _baseline(8, d_model=448, d_ff=1248),
    "wide-4": _baseline(4, d_model=640, d_ff=1728),
}


@dataclass(frozen=True)
class Recipe:
    """How long to train. A batch is ``batch_size`` whole episodes. Field names match the LM
    recipe where ``train.lr_at`` reads them (steps, lr, warmup_frac, final_lr_frac)."""

    steps: int
    batch_size: int
    log_every: int
    eval_every: int  # masked MSE on the held-out episodes
    n_val: int = 20  # held-out episodes
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_frac: float = 0.05
    final_lr_frac: float = 0.1
    grad_clip: float = 1.0


RECIPES: dict[str, Recipe] = {
    # Proves the pipeline end to end in a few minutes on a laptop.
    "smoke": Recipe(steps=100, batch_size=8, log_every=10, eval_every=50),
    # The real run: 2500 steps x 8 episodes = 20 passes over a 1000-episode dataset. Batch 8
    # because flat3 at batch 16 needs ~13 GB on MPS (the M1 Pro has 16 GB).
    "full": Recipe(steps=2500, batch_size=8, log_every=50, eval_every=250),
}


def count_params(cfg: ModelConfig, env: str = "halfcheetah") -> int:
    """Parameters of the whole policy (input projection, trunk, head) for ``env``'s sizes."""
    info = ENVS[env]
    with torch.device("meta"):  # shapes only, no memory
        policy = Policy(cfg, info.obs_dim, info.act_dim)
    return sum(p.numel() for p in policy.parameters())


if __name__ == "__main__":
    ref = count_params(MODELS["baseline"])
    print(f"{'model':<10}{'blocks':>7}{'depth':>6}{'d':>5}{'d_ff':>6}{'params':>12}{'vs base':>9}")
    for name, cfg in MODELS.items():
        n = count_params(cfg)
        print(
            f"{name:<10}{cfg.n_blocks:>7}{cfg.n_layers:>6}{cfg.d_model:>5}{cfg.d_ff:>6}"
            f"{n:>12,}{n / ref - 1:>+9.2%}"
        )
