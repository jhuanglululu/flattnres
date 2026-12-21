"""The width sweep is block-matched: flattening 24 blocks into G x L layers keeps the
parameter count of the 24-block baseline, adding only depth queries and norms."""

import pytest
import torch

from flattnres.config import Arch, ModelConfig
from flattnres.model import LanguageModel


def _n_params(cfg: ModelConfig) -> int:
    with torch.device("meta"):  # shapes only, no memory
        model = LanguageModel(cfg, vocab_size=8192)
    return sum(p.numel() for p in model.parameters())


def _cfg(arch: Arch, n_layers: int, groups: int = 1) -> ModelConfig:
    return ModelConfig(arch, d_model=512, n_heads=8, d_ff=1472, n_layers=n_layers, groups=groups)


def test_baseline_size() -> None:
    # 8192*512 tied embedding + 12 * (attn 4*512^2 + mlp 3*512*1472) + 25 norms * 512.
    assert _n_params(_cfg("baseline", 24)) == 43_921_920


@pytest.mark.parametrize("groups", [2, 3, 4, 6, 12])
def test_flat_matches_baseline_size(groups: int) -> None:
    flat = _cfg("flat", n_layers=24 // groups, groups=groups)
    assert flat.n_blocks == 24
    base = _n_params(_cfg("baseline", 24))
    assert abs(_n_params(flat) - base) / base < 0.0005
