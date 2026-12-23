"""Training step time and peak memory of model presets, with random weights and tokens.

    uv run python scripts/bench_step.py --device cuda --compile
    uv run python scripts/bench_step.py --device mps --models tiny tiny-baseline --seq 128

A step is what the trainer does per batch without the optimizer: zero_grad, forward,
cross-entropy, backward. The device is synced before and after each step. Reported per
model: the median step time over ``--steps`` steps after ``--warmup`` discarded steps, with
min and max, and the CUDA allocator's peak memory over the measured steps (None on MPS and
CPU, which have no peak counter).

Precision follows src/flattnres/train.py: on CUDA bf16 autocast; on MPS and CPU fp32.
``--compile`` (CUDA only) runs forward and cross-entropy as one torch.compile'd function;
backward goes through the compiled graph. Flat models use the reference depth path, the
only one that trains.

Appends one JSON line per model to ``--out``: the code version and hardware record of
flattnres.machine.environment (device name, torch version, dtype, compile flag), the batch
and sequence length, and the timings.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from flattnres.machine import environment
from flattnres.model import LanguageModel
from flattnres.presets import MODELS, VOCAB_SIZE
from flattnres.train import autocast

DEFAULT_MODELS = ["baseline", "flat2", "flat3", "flat4", "flat6", "flat12"]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(name: str, args: argparse.Namespace, dev: torch.device) -> dict:
    if dev.type == "cuda":  # release the previous model's cached blocks
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    torch.manual_seed(0)
    torch._dynamo.reset()  # each model compiles from scratch, as in its own training run
    model = LanguageModel(MODELS[name], VOCAB_SIZE).to(dev)
    tokens = torch.randint(0, VOCAB_SIZE, (args.batch, args.seq + 1), device=dev)
    x, y = tokens[:, :-1], tokens[:, 1:]

    def loss() -> torch.Tensor:
        with autocast(dev):
            logits = model(x)
        return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())

    loss_fn = torch.compile(loss) if args.compile else loss
    times = []
    for i in range(args.warmup + args.steps):
        if i == args.warmup and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(dev)
        t0 = time.perf_counter()
        model.zero_grad(set_to_none=True)
        loss_fn().backward()
        sync(dev)
        if i >= args.warmup:
            times.append(1000 * (time.perf_counter() - t0))
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None
    return {
        "model": name,
        "step_ms": statistics.median(times),
        "step_ms_min": min(times),
        "step_ms_max": max(times),
        "peak_mb": peak,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--compile", action="store_true", help="torch.compile (CUDA only)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=3, help="discarded steps")
    ap.add_argument("--steps", type=int, default=10, help="measured steps")
    ap.add_argument("--out", default="runs/bench/step.jsonl", help="JSONL file to append to")
    args = ap.parse_args()
    dev = torch.device(args.device)
    if args.compile and dev.type != "cuda":
        ap.error("--compile is CUDA only; MPS and CPU train eager")
    too_long = [m for m in args.models if args.seq > MODELS[m].max_seq_len]
    if too_long:
        ap.error(f"--seq {args.seq} exceeds max_seq_len of {too_long}")

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    meta = environment(dev, dtype, compiled=args.compile)
    meta |= {"batch": args.batch, "seq": args.seq, "warmup": args.warmup, "steps": args.steps}
    print(json.dumps(meta))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{'model':<14}{'step ms':>10}{'[min-max]':>20}{'peak MB':>10}")
    for name in args.models:
        r = measure(name, args, dev)
        peak = "-" if r["peak_mb"] is None else f"{r['peak_mb']:.0f}"
        print(
            f"{name:<14}{r['step_ms']:>10.1f}   [{r['step_ms_min']:7.1f}-{r['step_ms_max']:7.1f}]"
            f"{peak:>10}",
            flush=True,
        )
        with out.open("a") as f:
            f.write(json.dumps(meta | r) + "\n")
    print(f"\nappended {len(args.models)} lines to {out}")


if __name__ == "__main__":
    main()
