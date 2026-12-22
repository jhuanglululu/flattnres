"""The named presets keep the comparisons they exist for."""

import pytest

from flattnres.presets import MODELS, count_params

# The block-matched sweep, and the hybrid variants that redistribute flat3's 24 blocks.
SWEEP = ["flat2", "flat3", "flat4", "flat6", "flat12", "flat-grow", "flat-stem"]


@pytest.mark.parametrize("name", SWEEP)
def test_sweep_is_block_and_param_matched_to_the_baseline(name: str) -> None:
    base, flat = MODELS["baseline"], MODELS[name]
    assert flat.n_blocks == base.n_blocks == 24
    assert (flat.d_model, flat.d_ff, flat.head_dim) == (base.d_model, base.d_ff, base.head_dim)
    ref = count_params(base)
    assert abs(count_params(flat) - ref) / ref < 0.0005  # only depth queries and norms differ


@pytest.mark.parametrize("n_blocks", [8, 6, 4])
def test_iso_latency_baselines_keep_width_or_params(n_blocks: int) -> None:
    ref = count_params(MODELS["baseline"])
    shallow, wide = MODELS[f"baseline-{n_blocks}"], MODELS[f"wide-{n_blocks}"]
    assert shallow.n_blocks == wide.n_blocks == n_blocks
    assert shallow.d_model == MODELS["baseline"].d_model
    assert wide.head_dim == 64
    assert abs(count_params(wide) - ref) / ref < 0.005


def test_tiny_presets_are_block_matched() -> None:
    flat, base = MODELS["tiny"], MODELS["tiny-baseline"]
    assert flat.n_blocks == base.n_blocks
    assert flat.n_layers < base.n_layers
