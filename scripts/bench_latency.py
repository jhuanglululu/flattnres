"""Inference latency of model presets: prefill a prompt, then greedy decode, at batch 1.

    uv run python scripts/bench_latency.py --list
    uv run python scripts/bench_latency.py --device mps --dtype fp16
    uv run python scripts/bench_latency.py --device cuda --dtype bf16 --mode reduce-overhead

For each model (random weights): prefill a random prompt of P tokens into a preallocated
KV cache, then decode N tokens one at a time with greedy argmax. The device is synced
after every decode step, as a streaming app does to show each token, so a step's time is
its full latency including kernel-launch overhead.

Repeats run round-robin over the models: round r measures every model once before
round r + 1 starts, so slow drift (thermal throttling, background load) hits all models
alike. The first ``--warmup`` rounds are discarded. Reported: the median over rounds of
the prefill time and of the mean decode time per token, with min and max.

Modes: ``eager``; ``compile`` (torch.compile, default mode); ``reduce-overhead``
(torch.compile with CUDA graphs, CUDA only). Compiled modes show whether a latency gap
survives once launch overhead is removed.

Flat models decode with ``--depth-impl buffered`` by default: a fixed-size pool buffer,
so every depth read has the same shapes. With the reference path's growing pool, eager
MPS decode of flat2..flat4 is 8-9x slower (see fast_decode.py); that measures a kernel
cache artifact, not the architecture.

Writes one JSON file per invocation into ``--out`` with the device, dtype, mode, shapes,
torch version, git commit, and per model its config, parameter count, sequential depth
(blocks on the critical path: blocks for the baseline, layers for flat) and timings.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import statistics
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from flattnres.config import ModelConfig
from flattnres.flat import DEPTH_IMPLS, FlatTrunk
from flattnres.layers import KVCache
from flattnres.model import LanguageModel
from flattnres.presets import MODELS, VOCAB_SIZE, count_params

DEFAULT_MODELS = [
    "baseline",
    "flat2",
    "flat3",
    "flat4",
    "flat6",
    "flat12",
    "baseline-8",
    "baseline-6",
    "baseline-4",
    "wide-8",
    "wide-6",
    "wide-4",
]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

Step = Callable[[torch.Tensor, list[KVCache | None], torch.Tensor], torch.Tensor]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_name(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name()
    if platform.system() == "Darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return platform.processor() or platform.machine()


def git_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def sequential_depth(cfg: ModelConfig) -> int:
    """Blocks on the critical path: every block for the baseline, one per layer for flat.
    (Both equal n_layers, since a baseline layer is a single block.)"""
    return cfg.n_layers


def make_step(model: LanguageModel, mode: str) -> Step:
    """tokens (B, T) at positions pos (T,) -> greedy next token (B, 1), writing the caches.

    Only the last position goes through the LM head, as in a real prefill."""

    def step(tokens: torch.Tensor, caches: list[KVCache | None], pos: torch.Tensor):
        h = model.trunk(model.embed(tokens), caches, pos)[:, -1:]
        return F.linear(h, model.embed.weight).argmax(-1)

    if mode == "eager":
        return step
    compile_mode = None if mode == "compile" else mode
    return torch.compile(step, mode=compile_mode, fullgraph=True, dynamic=False)


class Bench:
    """One model, its decode state and the timings of every round."""

    def __init__(self, name: str, args: argparse.Namespace) -> None:
        self.name, self.cfg, self.args = name, MODELS[name], args
        dev, B, P, N = args.device, args.batch, args.prompt, args.new
        if P + N > self.cfg.max_seq_len:
            raise ValueError(f"{name}: P + N = {P + N} exceeds max_seq_len")
        torch.manual_seed(0)
        model = LanguageModel(self.cfg, VOCAB_SIZE).to(dev, DTYPES[args.dtype]).eval()
        self.depth_impl = None
        if isinstance(model.trunk, FlatTrunk):
            model.trunk.depth_impl = self.depth_impl = args.depth_impl
        self.step = make_step(model, args.mode)
        self.caches = model.new_caches(B, P + N)  # reused: every round overwrites it
        self.prompt = torch.randint(0, VOCAB_SIZE, (B, P), device=dev)
        positions = torch.arange(P + N, device=dev)
        self.prompt_pos = positions[:P]
        self.decode_pos = [positions[P + i : P + i + 1] for i in range(N)]
        self.prefill_ms: list[float] = []
        self.decode_ms: list[float] = []  # mean ms per decode step, one per round
        self.step_ms: list[float] = []  # every decode step of the measured rounds

    def run_round(self, keep: bool) -> None:
        dev, graphs = self.args.device, self.args.mode == "reduce-overhead"
        steps = []
        with torch.no_grad():
            if graphs:
                torch.compiler.cudagraph_mark_step_begin()
            sync(dev)
            t0 = time.perf_counter()
            token = self.step(self.prompt, self.caches, self.prompt_pos)
            sync(dev)
            prefill = time.perf_counter() - t0
            for pos in self.decode_pos:
                if graphs:  # the next replay reuses output memory, so copy the token out
                    token = token.clone()
                    torch.compiler.cudagraph_mark_step_begin()
                t = time.perf_counter()
                token = self.step(token, self.caches, pos)
                sync(dev)
                steps.append(time.perf_counter() - t)
        if keep:
            self.prefill_ms.append(1000 * prefill)
            self.decode_ms.append(1000 * statistics.fmean(steps))
            self.step_ms += [1000 * s for s in steps]

    def result(self) -> dict:
        def spread(xs: list[float]) -> dict:
            return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "rounds": xs}

        decode = statistics.median(self.decode_ms)
        q = statistics.quantiles(self.step_ms, n=10)
        return {
            "model": self.name,
            "config": dataclasses.asdict(self.cfg),
            "params": count_params(self.cfg),
            "sequential_depth": sequential_depth(self.cfg),
            "depth_impl": self.depth_impl,
            "prefill_ms": spread(self.prefill_ms),
            "decode_ms_per_token": spread(self.decode_ms),
            "decode_step_ms": {"p10": q[0], "p50": statistics.median(self.step_ms), "p90": q[-1]},
            "decode_tok_s": 1000 * self.args.batch / decode,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", action="store_true", help="list the model presets and exit")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--dtype", choices=DTYPES, default="fp32")
    ap.add_argument("--mode", choices=["eager", "compile", "reduce-overhead"], default="eager")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt", type=int, default=128, help="prompt length P")
    ap.add_argument("--new", type=int, default=256, help="decoded tokens N")
    ap.add_argument("--warmup", type=int, default=2, help="discarded rounds")
    ap.add_argument("--rounds", type=int, default=7, help="measured rounds")
    ap.add_argument(
        "--depth-impl",
        choices=DEPTH_IMPLS,
        default="buffered",
        help="flat models' depth path; 'buffered' has fixed shapes (see fast_decode.py)",
    )
    ap.add_argument("--out", default="runs/bench/latency", help="output folder")
    args = ap.parse_args()

    if args.list:
        print(f"{'model':<14}{'arch':>9}{'depth':>7}{'groups':>7}{'d':>6}{'d_ff':>6}{'params':>13}")
        for name, cfg in MODELS.items():
            groups = cfg.groups if cfg.group_schedule is None else "sched"
            print(
                f"{name:<14}{cfg.arch:>9}{sequential_depth(cfg):>7}{groups:>7}"
                f"{cfg.d_model:>6}{cfg.d_ff:>6}{count_params(cfg):>13,}"
            )
        return
    if args.mode == "reduce-overhead" and args.device != "cuda":
        ap.error("reduce-overhead (CUDA graphs) needs --device cuda")
    unknown = [m for m in args.models if m not in MODELS]
    if unknown:
        ap.error(f"unknown models {unknown}; see --list")

    meta = {
        "device": args.device,
        "device_name": device_name(args.device),
        "torch": torch.__version__,
        "git_commit": git_commit(),
        "dtype": args.dtype,
        "mode": args.mode,
        "batch": args.batch,
        "prompt": args.prompt,
        "new": args.new,
        "warmup_rounds": args.warmup,
        "rounds": args.rounds,
        "depth_impl": args.depth_impl,
        "vocab_size": VOCAB_SIZE,
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    print(json.dumps(meta))
    # Every model compiles the same step function (one graph for prefill, one for decode).
    # Allow that many graphs, and fail rather than silently fall back to eager.
    torch._dynamo.config.recompile_limit = 8 * len(args.models)
    torch._dynamo.config.accumulated_recompile_limit = 8 * len(args.models) + 64
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    benches = [Bench(name, args) for name in args.models]
    for r in range(args.warmup + args.rounds):
        for bench in benches:
            bench.run_round(keep=r >= args.warmup)
        print(f"round {r + 1}/{args.warmup + args.rounds} done", flush=True)

    results = [b.result() for b in benches]
    ref = next((r for r in results if r["model"] == "baseline"), results[0])
    ref_ms = ref["decode_ms_per_token"]["median"]
    print(
        f"\n{'model':<12}{'depth':>6}{'params':>8}{'prefill ms':>12}{'decode ms/tok':>15}"
        f"{'[min-max]':>16}{'tok/s':>8}  speed vs {ref['model']}"
    )
    for r in results:
        dec = r["decode_ms_per_token"]
        print(
            f"{r['model']:<12}{r['sequential_depth']:>6}{r['params'] / 1e6:>7.1f}M"
            f"{r['prefill_ms']['median']:>12.2f}{dec['median']:>15.2f}"
            f"   [{dec['min']:6.2f}-{dec['max']:6.2f}]{r['decode_tok_s']:>8.1f}"
            f"{ref_ms / dec['median']:>9.2f}x"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    shape = f"b{args.batch}-p{args.prompt}-n{args.new}"
    name = f"{args.device}-{args.dtype}-{args.mode}-{args.depth_impl}-{shape}-{stamp}.json"
    path = out / name
    path.write_text(json.dumps({**meta, "results": results}, indent=1) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
