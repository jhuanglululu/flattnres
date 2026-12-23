"""Named model shapes and training recipes.

    uv run python -m flattnres.presets      # parameter count of every model preset

Models are ``ModelConfig``s keyed by name. Recipes say how long and on what to train.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from .config import ModelConfig
from .model import LanguageModel

VOCAB_SIZE = 8192  # the committed tokenizer; train.py checks the dataset agrees


def _baseline(n_blocks: int, d_model: int = 512, d_ff: int = 1472) -> ModelConfig:
    return ModelConfig("baseline", d_model, n_heads=d_model // 64, d_ff=d_ff, n_layers=n_blocks)


def _flat(groups: int) -> ModelConfig:
    return ModelConfig("flat", 512, n_heads=8, d_ff=1472, n_layers=24 // groups, groups=groups)


MODELS: dict[str, ModelConfig] = {
    # Block-matched sweep: 24 blocks (12 attn + 12 mlp) at d=512, ~44M params each.
    # flatG has G parallel groups per layer and 24/G layers of sequential depth.
    "baseline": _baseline(24),
    **{f"flat{g}": _flat(g) for g in (2, 3, 4, 6, 12)},
    # Smoke and test sizes: 8 blocks, d=64.
    "tiny": ModelConfig("flat", 64, n_heads=4, d_ff=176, n_layers=4, groups=2, max_seq_len=128),
    "tiny-baseline": ModelConfig("baseline", 64, n_heads=4, d_ff=176, n_layers=8, max_seq_len=128),
}

# --- Shallower baselines for the latency-matched comparison (README section 3). ---
# - baseline-N: the sweep's width with N blocks, so fewer parameters. N = 8 / 6 / 4 is the
#   sequential depth of flat3 / flat4 / flat6.
# - wide-N: the sweep's ~44M parameters spent on a wider block (head_dim stays 64).
#   d_model is the multiple of 64 nearest the size where d_ff/d_model stays near the sweep's
#   2.875; d_ff (a multiple of 64) then brings the total within 0.5% of the 24-block
#   baseline. Check with `python -m flattnres.presets`.
# Each flat model is paired with the wide-N of equal or slightly higher decode latency,
# measured with scripts/bench_latency.py on an RTX 5090 (bf16, CUDA graphs). wide-16 was
# measured but not trained.
MODELS |= {
    "baseline-8": _baseline(8),
    "baseline-6": _baseline(6),
    "baseline-4": _baseline(4),
    "wide-18": _baseline(18, d_model=576, d_ff=1760),
    "wide-16": _baseline(16, d_model=640, d_ff=1664),
    "wide-12": _baseline(12, d_model=704, d_ff=2080),
    "wide-10": _baseline(10, d_model=768, d_ff=2240),
    "wide-8": _baseline(8, d_model=832, d_ff=2624),
    "wide-6": _baseline(6, d_model=960, d_ff=2880),
    "wide-4": _baseline(4, d_model=1152, d_ff=3456),
}

# --- Hybrid variants. ---
# Test whether depth attention is wasted in the bottom layers, where the pool holds few
# entries (in the first layer only the input, so all groups read the same thing). Both keep
# flat3's 24 blocks' worth of weights at d=512 and its sequential depth of 8 layers.
# - flat-grow: narrow bottom, wide top. Groups per layer 1,1,2,2,4,4,5,5 (12 attn + 12 mlp).
# - flat-stem: the first 4 layers are a plain wide residual stack (each block holds the
#   weights of 3 merged groups: 24 heads, or d_ff 3 * 1472); the stem's output is the
#   pool's only initial entry for 4 flat layers with G=3.
MODELS |= {
    "flat-grow": ModelConfig(
        "flat", 512, n_heads=8, d_ff=1472, n_layers=8, group_schedule=(1, 1, 2, 2, 4, 4, 5, 5)
    ),
    "flat-stem": ModelConfig(
        "flat", 512, n_heads=8, d_ff=1472, n_layers=8, groups=3, stem_layers=4
    ),
}


@dataclass(frozen=True)
class Recipe:
    """What to train on and for how long. Batches are ``batch_size`` windows of ``seq_len``
    tokens; ``micro_batch_size`` only splits a batch for memory (gradient accumulation)."""

    data: str  # dataset folder, see data.py
    tokens: int  # training budget; steps = tokens // (batch_size * seq_len)
    batch_size: int
    seq_len: int
    log_every: int
    eval_every: int  # val loss on the whole val split
    ckpt_every: int  # overwrite latest.pt
    micro_batch_size: int | None = None  # None: the whole batch at once
    lr: float = 3e-4
    weight_decay: float = 0.1
    warmup_frac: float = 0.02  # linear warmup over this fraction of the steps
    final_lr_frac: float = 0.1  # cosine decay ends at this fraction of the peak lr
    grad_clip: float = 1.0

    @property
    def steps(self) -> int:
        return self.tokens // (self.batch_size * self.seq_len)


RECIPES: dict[str, Recipe] = {
    # Local check that training works: the loss must drop clearly. 300 steps.
    "smoke": Recipe(
        data="datasets/smoke",
        tokens=300 * 16 * 128,
        batch_size=16,
        seq_len=128,
        log_every=10,
        eval_every=100,
        ckpt_every=100,
    ),
    # Short CUDA run that measures throughput and memory at the full shape. 500 steps.
    "pilot": Recipe(
        data="datasets/fineweb-edu-20M",
        tokens=500 * 32 * 1024,
        batch_size=32,
        seq_len=1024,
        log_every=10,
        eval_every=250,
        ckpt_every=250,
    ),
    # The real run: 1B tokens, 30,517 steps.
    "full": Recipe(
        data="datasets/fineweb-edu-2000M",
        tokens=1_000_000_000,
        batch_size=32,
        seq_len=1024,
        log_every=50,
        eval_every=1000,
        ckpt_every=500,
    ),
}
# The same recipe trained twice as long: does the flat/wide gap keep growing with tokens?
RECIPES["full-2b"] = replace(RECIPES["full"], tokens=2_000_000_000)


def count_params(cfg: ModelConfig, vocab_size: int = VOCAB_SIZE) -> int:
    """Total parameters of the language model, embedding included (it is tied to the head)."""
    with torch.device("meta"):  # shapes only, no memory
        model = LanguageModel(cfg, vocab_size)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    ref = count_params(MODELS["baseline"])
    print(f"{'model':<14}{'blocks':>7}{'layers':>7}{'d':>6}{'d_ff':>6}{'params':>13}{'vs base':>9}")
    for name, cfg in MODELS.items():
        n = count_params(cfg)
        print(
            f"{name:<14}{cfg.n_blocks:>7}{cfg.n_layers:>7}{cfg.d_model:>6}{cfg.d_ff:>6}"
            f"{n:>13,}{n / ref - 1:>+9.2%}"
        )
