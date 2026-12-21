"""The control experiment's contracts: episode batches line inputs up with targets and keep
padding out of the loss, a policy acting one step at a time computes what it was trained to
compute on the whole episode, and the presets keep their comparisons. No network."""

import numpy as np
import pytest
import torch

from flattnres.config import ModelConfig
from flattnres.control.data import make_batch, pad_episodes
from flattnres.control.policy import Policy, masked_mse
from flattnres.control.presets import MODELS, count_params
from flattnres.control.rollout import prepare_for_decode
from flattnres.flat import DEPTH_IMPLS, FlatTrunk


def _episodes():
    # Two episodes, 4 and 2 steps. obs_t = [t, 10*episode], action_t = [100*episode + t].
    obs = [np.array([[t, 10 * e] for t in range(n + 1)], float) for e, n in ((0, 4), (1, 2))]
    act = [np.array([[100 * e + t] for t in range(n)], float) for e, n in ((0, 4), (1, 2))]
    return pad_episodes(obs, act, [0.0, 0.0])


def test_batch_pairs_each_observation_with_the_previous_action_and_targets_its_own():
    b = make_batch(_episodes(), torch.tensor([1, 0]))
    assert b.mask.tolist() == [[True, True, False, False], [True, True, True, True]]
    # Episode 1 (row 0): obs t = 0, 1; previous actions 0 (none yet), 100; targets 100, 101.
    assert b.obs[0, :2].tolist() == [[0, 10], [1, 10]]
    assert b.prev_act[0, :2, 0].tolist() == [0, 100]
    assert b.act[0, :2, 0].tolist() == [100, 101]
    # Episode 0 (row 1): previous actions 0, 0, 1, 2; targets 0, 1, 2, 3.
    assert b.prev_act[1, :, 0].tolist() == [0, 0, 1, 2]
    assert b.act[1, :, 0].tolist() == [0, 1, 2, 3]


def test_padding_steps_contribute_no_loss():
    b = make_batch(_episodes(), torch.tensor([1, 0]))
    pred = torch.zeros_like(b.act)
    # Real-step errors: row 0 targets 100, 101; row 1 targets 0..3. Mean of the six squares.
    expected = (100**2 + 101**2 + 0 + 1 + 4 + 9) / 6
    assert masked_mse(pred, b.act, b.mask).item() == pytest.approx(expected)
    garbage = pred.clone()
    garbage[0, 2:] = float("nan")  # whatever the policy outputs at padding is ignored
    assert masked_mse(garbage, b.act, b.mask).item() == pytest.approx(expected)


TINY = {
    "baseline": ModelConfig("baseline", d_model=32, n_heads=4, d_ff=48, n_layers=6, max_seq_len=32),
    "flat": ModelConfig(
        "flat", d_model=32, n_heads=4, d_ff=48, n_layers=3, groups=2, max_seq_len=32
    ),
}


@pytest.mark.parametrize(
    ("arch", "depth_impl"), [("baseline", "reference")] + [("flat", i) for i in DEPTH_IMPLS]
)
def test_acting_step_by_step_matches_the_whole_episode_forward(arch: str, depth_impl: str):
    policy = Policy(TINY[arch], obs_dim=5, act_dim=3).eval()
    with torch.no_grad():
        policy.set_obs_stats(torch.randn(5), torch.rand(5) + 0.5)
        for name, p in policy.named_parameters():
            if name.endswith("depth_query"):  # off their zero init
                p.normal_()
    T = 12
    obs, prev_act = torch.randn(1, T, 5), torch.rand(1, T, 3) * 2 - 1
    with torch.no_grad():
        full = policy(obs, prev_act)  # the training forward (reference depth path)
        prepare_for_decode(policy)
        if isinstance(policy.trunk, FlatTrunk):
            policy.trunk.depth_impl = depth_impl  # type: ignore[assignment]
        caches = policy.new_caches(1, max_len=20)
        steps = [
            policy(obs[:, t : t + 1], prev_act[:, t : t + 1], caches, torch.tensor([t]))
            for t in range(T)
        ]
    torch.testing.assert_close(torch.cat(steps, dim=1), full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("flat", "wide", "depth"), [("flat3", "wide-8", 8), ("flat6", "wide-4", 4)]
)
def test_presets_match_blocks_depth_and_params(flat: str, wide: str, depth: int):
    base = MODELS["baseline"]
    assert MODELS[flat].n_blocks == base.n_blocks == 24
    assert MODELS[flat].n_layers == MODELS[wide].n_layers == depth  # same sequential depth
    assert MODELS[wide].head_dim == base.head_dim == 64
    ref = count_params(base)
    for name in (flat, wide):
        assert abs(count_params(MODELS[name]) - ref) / ref < 0.01
