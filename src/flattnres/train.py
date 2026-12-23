"""Language-model pretraining: one plain loop.

    uv run scripts/train.py --model flat3 --recipe full --seed 0

A run directory (default ``runs/<model>/<recipe>/<seed>/``) holds:

- ``log.jsonl``: one JSON record per line, each with a ``type``. The first is ``meta`` (configs,
  seed, parameter count, code version, hardware). Then ``train`` records every ``log_every``
  steps and ``eval`` records every ``eval_every`` steps. A ``resume`` record marks where a
  resumed run picked up, with the hardware it resumed on.
- ``latest.pt``: the full training state (model, optimizer, step, RNG states), overwritten every
  ``ckpt_every`` steps and at the end. ``--resume`` continues from it and replays the same batches.
- ``final.pt``: model weights and config only, written when the run finishes.

Mechanics: AdamW with betas (0.9, 0.95); weight decay on matrices only (see ``param_groups``);
linear warmup then cosine decay to ``final_lr_frac`` of the peak; gradient-norm clipping. On
CUDA the model runs under bf16 autocast and torch.compile; on MPS and CPU it runs fp32 eager.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .data import open_split, read_meta, train_batch, val_batches
from .machine import ROOT, environment, pick_device
from .model import LanguageModel
from .presets import Recipe
from .tokenizer import load_tokenizer, tokenizer_hash


def build_model(cfg: ModelConfig, vocab_size: int) -> LanguageModel:
    return LanguageModel(cfg, vocab_size)


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decay every matrix (2-D and grouped 3-D weights, and the tied embedding). Skip vectors
    (norm scales) and the depth queries: decay pulls the queries back toward their zero init,
    where every group reads the same pool average and the parallel groups collapse."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        skip = p.ndim < 2 or name.endswith("depth_query")
        (no_decay if skip else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


class Schedule(Protocol):
    """The recipe fields ``lr_at`` reads; the LM and the control ``Recipe`` both have them."""

    @property
    def steps(self) -> int: ...
    @property
    def lr(self) -> float: ...
    @property
    def warmup_frac(self) -> float: ...
    @property
    def final_lr_frac(self) -> float: ...


def lr_at(step: int, recipe: Schedule) -> float:
    """Linear warmup to ``recipe.lr``, then cosine decay to ``final_lr_frac * lr`` at the last
    step. ``step`` counts from 0."""
    total = recipe.steps
    warmup = max(1, round(recipe.warmup_frac * total))
    if step < warmup:
        return recipe.lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - 1 - warmup))
    final = recipe.final_lr_frac
    return recipe.lr * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress)))


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model: nn.Module, val, seq_len: int, batch_size: int, device: torch.device) -> float:
    """Mean loss in nats per token over the whole val split."""
    model.eval()
    total, count = torch.zeros((), device=device), 0
    for x, y in val_batches(val, batch_size, seq_len):
        with autocast(device):
            logits = model(x.to(device))
        total += F.cross_entropy(
            logits.flatten(0, 1).float(), y.to(device).flatten(), reduction="sum"
        )
        count += y.numel()
    model.train()
    return total.item() / count


def write(log, record: dict) -> None:
    log.write(json.dumps(record) + "\n")
    log.flush()


def save_atomic(obj: dict, path: Path) -> None:
    """Write then rename, so a run killed mid-save keeps the previous file intact."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(
    cfg: ModelConfig,
    recipe: Recipe,
    out_dir: str | Path,
    *,
    seed: int = 0,
    data_dir: str | Path | None = None,
    device: str | None = None,
    resume: bool = False,
    stop_at: int | None = None,
    label: str = "",
) -> None:
    """Train ``cfg`` with ``recipe`` and write the run to ``out_dir`` (see module docstring).

    ``stop_at`` ends the run early after that step, with ``latest.pt`` saved for ``resume``;
    the lr schedule still follows the full recipe.
    """
    out_dir, dev = Path(out_dir), pick_device(device)
    data_dir = Path(data_dir) if data_dir else ROOT / recipe.data
    meta = read_meta(data_dir)
    vocab_size = load_tokenizer().get_vocab_size()
    if (meta["vocab_size"], meta["tokenizer_sha256"]) != (vocab_size, tokenizer_hash()):
        raise ValueError(f"{data_dir} was tokenized with a different tokenizer")
    if recipe.seq_len > cfg.max_seq_len:
        raise ValueError(f"seq_len {recipe.seq_len} > model max_seq_len {cfg.max_seq_len}")
    micro = recipe.micro_batch_size or recipe.batch_size
    if recipe.batch_size % micro:
        raise ValueError("batch_size must be a multiple of micro_batch_size")
    total, stop = recipe.steps, min(stop_at or recipe.steps, recipe.steps)
    train_tokens, val_tokens = open_split(data_dir, "train"), open_split(data_dir, "val")

    torch.manual_seed(seed)  # weight init
    data_rng = torch.Generator().manual_seed(seed)  # batch order, independent of the device
    model = build_model(cfg, vocab_size).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        param_groups(model, recipe.weight_decay), lr=recipe.lr, betas=(0.9, 0.95)
    )
    configs = {"model": asdict(cfg), "recipe": asdict(recipe)}

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, latest_path = out_dir / "log.jsonl", out_dir / "latest.pt"
    start = 0
    if resume and latest_path.exists():
        state = torch.load(latest_path, map_location="cpu", weights_only=True)
        # Rebuild the saved model config, so fields added to ModelConfig since the
        # checkpoint was written compare at their defaults.
        saved = state["configs"] | {"model": asdict(ModelConfig(**state["configs"]["model"]))}
        if saved != configs:
            raise ValueError(f"{latest_path} was written by a different model or recipe")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        data_rng.set_state(state["data_rng"])
        torch.set_rng_state(state["torch_rng"])
        start = state["step"]
        # Drop records the dead run logged after its last checkpoint; they are redone.
        records = [json.loads(line) for line in log_path.read_text().splitlines()]
        kept = [r for r in records if r.get("step", 0) <= start]  # meta has no step
        log_path.write_text("".join(json.dumps(r) + "\n" for r in kept))
    elif latest_path.exists() or log_path.exists():
        raise FileExistsError(f"{out_dir} already holds a run; pass --resume or another --out")

    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
        model.compile()
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    env = environment(dev, dtype, compiled=dev.type == "cuda")
    log = log_path.open("a" if start else "w")
    if start == 0:
        first = {"type": "meta", "label": label, "seed": seed, "params": n_params}
        first |= {"steps": total, "data": str(data_dir)}
        write(log, first | {"tokenizer_sha256": meta["tokenizer_sha256"], **configs, **env})
    else:
        write(log, {"type": "resume", "step": start, **env})
    print(
        f"{label or 'run'}: {n_params / 1e6:.1f}M params, {total} steps on {env['device_name']}",
        flush=True,
    )

    tokens_per_step = recipe.batch_size * recipe.seq_len
    bytes_per_token = meta["val"]["bytes"] / meta["val"]["tokens"]
    loss_sum, timer, steps_timed = torch.zeros((), device=dev), time.perf_counter(), 0
    for step in range(start, stop + 1):
        # `step` steps are done here: evaluate and checkpoint, then run the next one.
        paused = time.perf_counter()  # eval and checkpoint time is left out of tokens/s
        if (step % recipe.eval_every == 0 or step == total) and (step > start or step == 0):
            val_loss = evaluate(model, val_tokens, recipe.seq_len, micro, dev)
            bpb = val_loss / bytes_per_token / math.log(2)
            rec = {"type": "eval", "step": step, "tokens": step * tokens_per_step}
            write(log, rec | {"val_loss": val_loss, "val_bpb": bpb})
            print(f"step {step:>6}  val loss {val_loss:.4f}  bpb {bpb:.4f}", flush=True)
        if step > start and (step % recipe.ckpt_every == 0 or step == stop):
            state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}
            # Training draws no randomness besides the batches; the torch RNG is kept anyway.
            state |= {"data_rng": data_rng.get_state(), "torch_rng": torch.get_rng_state()}
            save_atomic(state | {"configs": configs}, latest_path)
        if step == stop:
            break
        timer += time.perf_counter() - paused

        lr = lr_at(step, recipe)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = train_batch(train_tokens, recipe.batch_size, recipe.seq_len, data_rng)
        for xm, ym in zip(x.split(micro), y.split(micro), strict=True):
            with autocast(dev):
                logits = model(xm.to(dev))
            loss = F.cross_entropy(logits.flatten(0, 1).float(), ym.to(dev).flatten())
            (loss * len(xm) / recipe.batch_size).backward()
            loss_sum += loss.detach() * len(xm) / recipe.batch_size
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        steps_timed += 1

        done = step + 1
        if done % recipe.log_every == 0 or done == stop:
            train_loss = loss_sum.item() / steps_timed  # .item() waits for the GPU
            step_time = (time.perf_counter() - timer) / steps_timed
            tokens_per_s, gnorm = tokens_per_step / step_time, grad_norm.item()
            rec = {"type": "train", "step": done, "tokens": done * tokens_per_step}
            rec |= {"loss": train_loss, "lr": lr, "grad_norm": gnorm}
            write(log, rec | {"tokens_per_s": tokens_per_s, "step_time": step_time})
            print(
                f"step {done:>6}  loss {train_loss:.4f}  lr {lr:.2e}  gnorm {gnorm:.2f}"
                f"  {tokens_per_s / 1e3:.1f}k tok/s  {step_time * 1e3:.0f} ms/step",
                flush=True,
            )
            loss_sum.zero_()
            timer, steps_timed = time.perf_counter(), 0
    log.close()

    if stop == total:
        final = {"model_config": asdict(cfg), "vocab_size": vocab_size}
        save_atomic(final | {"model": model.state_dict()}, out_dir / "final.pt")
