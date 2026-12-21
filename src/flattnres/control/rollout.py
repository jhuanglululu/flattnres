"""Acting in the simulator: one trunk decode step per control step, at batch 1.

The policy keeps a preallocated KV cache for the whole episode. At step t it takes the
observation and its own previous action, runs one decode step at position t, and returns
the action. Episodes run on the dataset's environment (``recover_environment``), from fixed
reset seeds, so every model meets the same initial states.

Scores: the undiscounted return, normalized two ways, both as 100 * (R - low) / (high - low):

- ``d4rl``: the D4RL reference returns (see ``data.ENVS``), the convention in the literature.
- ``dataset``: low = a uniform-random policy on the same environment and seeds, high = the
  mean return of the dataset's episodes (the expert that BC imitates), so 100 = the expert.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import numpy as np
import torch

from ..flat import FlatTrunk
from ..layers import KVCache
from .data import ENVS, load_dataset
from .policy import Policy
from .presets import MAX_EPISODE_LEN

EVAL_SEED = 10_000  # episode i resets with seed EVAL_SEED + i, apart from the dataset's seeds

Step = Callable[[torch.Tensor, torch.Tensor, list[KVCache | None], torch.Tensor], torch.Tensor]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def prepare_for_decode(policy: Policy) -> Policy:
    """Eval mode, and flat trunks on the fixed-shape inference path."""
    if isinstance(policy.trunk, FlatTrunk):
        policy.trunk.depth_impl = "buffered"
    return policy.eval()


def make_step(policy: Policy, mode: str = "eager") -> Step:
    """obs (1, 1, obs_dim), prev_act (1, 1, act_dim) at position pos (1,) -> action
    (1, 1, act_dim), writing the caches. ``mode``: eager, compile, or reduce-overhead (CUDA
    graphs), as in scripts/bench_latency.py."""

    def step(obs, prev_act, caches, pos):
        return policy(obs, prev_act, caches, pos)

    if mode == "eager":
        return step
    compile_mode = None if mode == "compile" else mode
    return torch.compile(step, mode=compile_mode, fullgraph=True, dynamic=False)


@torch.no_grad()
def run_episode(policy: Policy, env, seed: int) -> dict:
    """One episode at batch 1, eager. Returns its return, length, and the wall time of each
    control step (observation to device, decode step, action back to the CPU)."""
    dev = policy.obs_mean.device
    dtype = policy.obs_mean.dtype
    step = make_step(policy)
    caches = policy.new_caches(1, MAX_EPISODE_LEN)
    positions = torch.arange(MAX_EPISODE_LEN, device=dev)
    act_dim = env.action_space.shape[0]
    prev_act = torch.zeros(1, 1, act_dim, device=dev, dtype=dtype)
    obs, _ = env.reset(seed=seed)
    total, times = 0.0, []
    for t in range(MAX_EPISODE_LEN):
        sync(dev)
        start = time.perf_counter()
        obs_t = torch.as_tensor(obs, dtype=dtype).view(1, 1, -1).to(dev)
        act = step(obs_t, prev_act, caches, positions[t : t + 1])
        action = act.view(-1).float().cpu().numpy()  # waits for the device
        times.append(time.perf_counter() - start)
        prev_act = act
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    return {"return": total, "length": t + 1, "step_ms": [1000 * s for s in times]}


def random_returns(env, n: int) -> list[float]:
    """Returns of a uniform-random policy from the evaluation seeds."""
    out = []
    for i in range(n):
        env.reset(seed=EVAL_SEED + i)
        env.action_space.seed(EVAL_SEED + i)
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total += float(reward)
            done = terminated or truncated
        out.append(total)
    return out


def evaluate(policy: Policy, env_name: str, n_episodes: int, quality: str = "expert") -> dict:
    """Roll out ``n_episodes`` and score them (see the module docstring)."""
    ds = load_dataset(env_name, quality)
    env = ds.recover_environment()
    dataset_return = float(
        np.mean(
            [m["rewards_sum"] for m in ds.storage.get_episode_metadata(range(ds.total_episodes))]
        )
    )
    random_return = statistics.fmean(random_returns(env, n_episodes))
    prepare_for_decode(policy)
    episodes = [run_episode(policy, env, EVAL_SEED + i) for i in range(n_episodes)]
    env.close()

    info = ENVS[env_name]
    returns = [e["return"] for e in episodes]
    d4rl = [100 * (r - info.d4rl_random) / (info.d4rl_expert - info.d4rl_random) for r in returns]
    rel = [100 * (r - random_return) / (dataset_return - random_return) for r in returns]
    step_ms = [s for e in episodes for s in e["step_ms"][10:]]  # skip each episode's warmup
    return {
        "episodes": n_episodes,
        "seeds": [EVAL_SEED + i for i in range(n_episodes)],
        "returns": returns,
        "lengths": [e["length"] for e in episodes],
        "return_mean": statistics.fmean(returns),
        "return_std": statistics.pstdev(returns),
        "score_d4rl_mean": statistics.fmean(d4rl),
        "score_d4rl_std": statistics.pstdev(d4rl),
        "score_dataset_mean": statistics.fmean(rel),
        "score_dataset_std": statistics.pstdev(rel),
        "dataset_return": dataset_return,
        "random_return": random_return,
        "d4rl_ref": [info.d4rl_random, info.d4rl_expert],
        "rollout_step_ms_median": statistics.median(step_ms),
    }


def summary(result: dict) -> str:
    """One line: return, both normalized scores, eager step time of the rollout."""
    return (
        f"return {result['return_mean']:.0f} +- {result['return_std']:.0f}"
        f"  score d4rl {result['score_d4rl_mean']:.1f}"
        f"  dataset {result['score_dataset_mean']:.1f} +- {result['score_dataset_std']:.1f}"
        f"  {result['rollout_step_ms_median']:.2f} ms/step"
    )
