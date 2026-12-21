"""Offline MuJoCo locomotion datasets (Minari) as padded episodes, and the training batches.

Every timestep t of an episode is one token built from (observation_t, action_{t-1}), with a
zero previous action at t = 0. The target at token t is action_t. A training sample is a whole
episode from its first step, so a policy that has trained on it has seen every history length
it meets when it acts in the simulator, one step at a time from the episode start.

Episodes shorter than the dataset's longest are padded at the end, so every batch has the
same shape (one compiled graph), and ``mask`` marks the real steps. Causal attention means a
real step never attends to padding (padding comes after it), so the mask is needed only in
the loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class EnvInfo:
    dataset: str  # Minari id, quality left as {quality}
    obs_dim: int
    act_dim: int
    # D4RL reference returns (random policy, expert policy) from D4RL's d4rl/infos.py
    # (REF_MIN_SCORE / REF_MAX_SCORE). D4RL measured them on the v2 environments; the Minari
    # datasets use v5. Kept as the conventional normalization next to the dataset-relative one.
    d4rl_random: float
    d4rl_expert: float


ENVS: dict[str, EnvInfo] = {
    "halfcheetah": EnvInfo("mujoco/halfcheetah/{quality}-v0", 17, 6, -280.178953, 12135.0),
    "hopper": EnvInfo("mujoco/hopper/{quality}-v0", 11, 3, -20.272305, 3234.3),
    "walker2d": EnvInfo("mujoco/walker2d/{quality}-v0", 17, 6, 1.629008, 4592.3),
}


@dataclass
class Episodes:
    """N episodes padded to the longest: obs (N, T, obs_dim), act (N, T, act_dim) float32,
    lengths (N,) int64, returns (N,) float64 (undiscounted dataset returns)."""

    obs: torch.Tensor
    act: torch.Tensor
    lengths: torch.Tensor
    returns: torch.Tensor

    def __len__(self) -> int:
        return len(self.lengths)

    def subset(self, idx: torch.Tensor) -> Episodes:
        return Episodes(self.obs[idx], self.act[idx], self.lengths[idx], self.returns[idx])

    def split(self, n_val: int, seed: int = 0) -> tuple[Episodes, Episodes]:
        """A fixed random set of ``n_val`` episodes held out for validation (same for every
        model and training seed), and the rest."""
        perm = torch.randperm(len(self), generator=torch.Generator().manual_seed(seed))
        return self.subset(perm[n_val:]), self.subset(perm[:n_val])

    def obs_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and std of the observations over the real (unpadded) steps."""
        valid = self.obs[step_mask(self.lengths, self.obs.shape[1])]
        return valid.mean(0), valid.std(0).clamp_min(1e-3)


def step_mask(lengths: torch.Tensor, T: int) -> torch.Tensor:
    """(N, T) bool: True at the real steps of each episode."""
    return torch.arange(T)[None, :] < lengths[:, None]


def pad_episodes(obs: list[np.ndarray], act: list[np.ndarray], returns: list[float]) -> Episodes:
    """Stack episodes of different lengths, zero-padded at the end."""
    lengths = torch.tensor([len(a) for a in act])
    N, T = len(act), int(lengths.max())
    obs_t = torch.zeros(N, T, obs[0].shape[-1])
    act_t = torch.zeros(N, T, act[0].shape[-1])
    for i, (o, a) in enumerate(zip(obs, act, strict=True)):
        obs_t[i, : len(a)] = torch.from_numpy(np.asarray(o[: len(a)], dtype=np.float32))
        act_t[i, : len(a)] = torch.from_numpy(np.asarray(a, dtype=np.float32))
    return Episodes(obs_t, act_t, lengths, torch.tensor(returns, dtype=torch.float64))


def load_dataset(env: str, quality: str = "expert"):
    """The Minari dataset, downloaded to the Minari cache on first use."""
    import minari  # imported here so the rest of the package works without the dataset tools

    return minari.load_dataset(ENVS[env].dataset.format(quality=quality), download=True)


def load_episodes(env: str, quality: str = "expert") -> Episodes:
    """Every episode of the dataset. Minari stores T + 1 observations per episode (the last
    one after the final action); the final one has no action to predict and is dropped."""
    ds = load_dataset(env, quality)
    obs, act, ret = [], [], []
    for ep in ds.iterate_episodes():
        obs.append(ep.observations[:-1])
        act.append(ep.actions)
        ret.append(float(ep.rewards.sum()))
    return pad_episodes(obs, act, ret)


@dataclass
class Batch:
    """B episodes padded to the dataset's longest, T. obs (B, T, obs_dim) and prev_act
    (B, T, act_dim) are the inputs, act (B, T, act_dim) the targets, mask (B, T) the real
    steps."""

    obs: torch.Tensor
    prev_act: torch.Tensor
    act: torch.Tensor
    mask: torch.Tensor

    def to(self, device: torch.device) -> Batch:
        return Batch(*(t.to(device) for t in (self.obs, self.prev_act, self.act, self.mask)))


def make_batch(episodes: Episodes, idx: torch.Tensor) -> Batch:
    act = episodes.act[idx]
    prev_act = torch.cat([torch.zeros_like(act[:, :1]), act[:, :-1]], dim=1)
    return Batch(episodes.obs[idx], prev_act, act, step_mask(episodes.lengths[idx], act.shape[1]))


def train_batch(episodes: Episodes, batch_size: int, gen: torch.Generator) -> Batch:
    """``batch_size`` episodes drawn uniformly with replacement."""
    return make_batch(episodes, torch.randint(len(episodes), (batch_size,), generator=gen))


def val_batches(episodes: Episodes, batch_size: int):
    """Every episode once, in order."""
    for start in range(0, len(episodes), batch_size):
        yield make_batch(episodes, torch.arange(start, min(start + batch_size, len(episodes))))
