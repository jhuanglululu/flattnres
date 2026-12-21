"""Behavior cloning of a policy preset on a Minari dataset: one plain loop.

    uv run scripts/train_policy.py --env halfcheetah --model flat3 --recipe full --seed 0

A run directory (default ``runs/control/<env>/<model>/<seed>/``) holds:

- ``log.jsonl``: a ``meta`` record (configs, dataset, seed, parameter count, code version,
  hardware), then ``train`` records every ``log_every`` steps and ``eval`` records (held-out
  masked MSE) every ``eval_every`` steps.
- ``final.pt``: the policy's weights (observation statistics included) and what is needed to
  rebuild it (``load_policy``).
- ``eval.json``: simulator scores, written by ``scripts/train_policy.py`` or
  ``scripts/eval_policy.py``.

Mechanics are the LM trainer's (``train.param_groups``, ``train.lr_at``): AdamW, no decay on
vectors and depth queries, warmup then cosine decay, gradient clipping. On CUDA the policy
runs under bf16 autocast and torch.compile; on MPS and CPU fp32 eager. Runs are short (minutes
on a GPU), so there is no resume.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..machine import environment, pick_device
from ..train import autocast, lr_at, param_groups, save_atomic, write
from .data import ENVS, Episodes, load_episodes, train_batch, val_batches
from .policy import Policy, masked_mse
from .presets import Recipe


@torch.no_grad()
def val_loss(policy: Policy, episodes: Episodes, batch_size: int, device: torch.device) -> float:
    """Masked MSE over every real step of the held-out episodes."""
    policy.eval()
    total, steps = torch.zeros((), device=device), 0
    for batch in val_batches(episodes, batch_size):
        b = batch.to(device)
        with autocast(device):
            pred = policy(b.obs, b.prev_act)
        n = int(batch.mask.sum())
        total += masked_mse(pred, b.act, b.mask) * n
        steps += n
    policy.train()
    return total.item() / steps


def train(
    cfg: ModelConfig,
    recipe: Recipe,
    env: str,
    out_dir: str | Path,
    *,
    seed: int = 0,
    quality: str = "expert",
    device: str | None = None,
    episodes: Episodes | None = None,
    label: str = "",
) -> Policy:
    """Train ``cfg`` on ``env``'s dataset and write the run to ``out_dir`` (see the module
    docstring). ``episodes`` replaces the Minari dataset (tests)."""
    out_dir, dev = Path(out_dir), pick_device(device)
    info = ENVS[env]
    episodes = episodes if episodes is not None else load_episodes(env, quality)
    if episodes.obs.shape[1] > cfg.max_seq_len:
        raise ValueError(f"episodes of {episodes.obs.shape[1]} steps > max_seq_len")
    train_eps, val_eps = episodes.split(recipe.n_val)

    torch.manual_seed(seed)  # weight init
    data_rng = torch.Generator().manual_seed(seed)  # batch order, independent of the device
    policy = Policy(cfg, info.obs_dim, info.act_dim)
    policy.set_obs_stats(*train_eps.obs_stats())
    policy.to(dev)
    n_params = sum(p.numel() for p in policy.parameters())
    opt = torch.optim.AdamW(
        param_groups(policy, recipe.weight_decay), lr=recipe.lr, betas=(0.9, 0.95)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    if log_path.exists():
        raise FileExistsError(f"{out_dir} already holds a run; pass another --out")
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        policy.compile()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    env_rec = environment(dev, dtype, compiled=dev.type == "cuda")
    configs = {"model": asdict(cfg), "recipe": asdict(recipe)}
    data = {"env": env, "quality": quality, "dataset": info.dataset.format(quality=quality)}
    data |= {"episodes": len(episodes), "train_episodes": len(train_eps)}
    data |= {"steps_in_data": int(episodes.lengths.sum())}
    log = log_path.open("w")
    first = {"type": "meta", "label": label, "seed": seed, "params": n_params, **data}
    write(log, first | configs | env_rec)
    print(f"{label or 'run'}: {n_params / 1e6:.2f}M params, {recipe.steps} steps on {dev}")

    started = timer = time.perf_counter()
    loss_sum, steps_timed = torch.zeros((), device=dev), 0
    for step in range(recipe.steps + 1):
        paused = time.perf_counter()  # eval time is left out of step_time
        if step % recipe.eval_every == 0 or step == recipe.steps:
            loss = val_loss(policy, val_eps, recipe.batch_size, dev)
            write(log, {"type": "eval", "step": step, "val_mse": loss})
            print(f"step {step:>5}  val mse {loss:.5f}", flush=True)
        if step == recipe.steps:
            break
        timer += time.perf_counter() - paused

        lr = lr_at(step, recipe)  # type: ignore[arg-type]  # reads steps, lr, warmup/final fracs
        for group in opt.param_groups:
            group["lr"] = lr
        b = train_batch(train_eps, recipe.batch_size, data_rng).to(dev)
        with autocast(dev):
            pred = policy(b.obs, b.prev_act)
        loss = masked_mse(pred, b.act, b.mask)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), recipe.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss_sum += loss.detach()
        steps_timed += 1

        done = step + 1
        if done % recipe.log_every == 0 or done == recipe.steps:
            train_loss = loss_sum.item() / steps_timed  # .item() waits for the device
            step_time = (time.perf_counter() - timer) / steps_timed
            rec = {"type": "train", "step": done, "mse": train_loss, "lr": lr}
            write(log, rec | {"grad_norm": grad_norm.item(), "step_time": step_time})
            print(
                f"step {done:>5}  mse {train_loss:.5f}  lr {lr:.2e}  {step_time * 1e3:.0f} ms/step",
                flush=True,
            )
            loss_sum.zero_()
            timer, steps_timed = time.perf_counter(), 0
    wall = time.perf_counter() - started
    write(log, {"type": "done", "wall_s": wall})
    log.close()

    final = {"model_config": asdict(cfg), "env": env, "quality": quality}
    save_atomic(final | {"model": policy.state_dict()}, out_dir / "final.pt")
    return policy


def load_policy(path: str | Path, device: str | torch.device = "cpu") -> tuple[Policy, dict]:
    """The policy saved in a run's ``final.pt``, and the saved record (env, quality, config)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    info = ENVS[state["env"]]
    policy = Policy(ModelConfig(**state["model_config"]), info.obs_dim, info.act_dim)
    policy.load_state_dict(state["model"])
    return policy.to(device), state


def write_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")
