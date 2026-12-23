"""Per-control-step latency of the policy presets at batch 1.

    uv run python scripts/bench_policy.py --device cpu
    uv run python scripts/bench_policy.py --device mps
    uv run python scripts/bench_policy.py --device cuda --dtype bf16 --mode reduce-overhead

A control step is what the robot loop does every tick: copy the observation to the device,
run one decode step of the policy (input projection, trunk with its KV cache, head), and
copy the action back to the CPU, which waits for the device. Weights are random; latency does
not depend on them. Flat trunks use ``depth_impl="buffered"`` (fixed shapes).

The KV cache holds a whole episode (1000 steps) and attention reads the full buffer with a
mask, so a step's cost does not depend on its position. Each round runs ``--steps`` steps at
positions spread over the episode. Rounds run round-robin over the models, so slow drift hits
all alike; the first ``--warmup`` rounds are discarded. Reported: the median over rounds of
the mean step time, min and max, and p10/p50/p90 over all measured steps. Measurement follows
scripts/bench_latency.py (modes eager, compile, reduce-overhead = CUDA graphs).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch

from flattnres.control.data import ENVS
from flattnres.control.policy import Policy
from flattnres.control.presets import MAX_EPISODE_LEN, MODELS, count_params
from flattnres.control.rollout import make_step, prepare_for_decode, sync
from flattnres.machine import environment

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class Bench:
    """One model, its decode state and the timings of every round."""

    def __init__(self, name: str, args: argparse.Namespace) -> None:
        self.name, self.cfg, self.args = name, MODELS[name], args
        dev, dtype = torch.device(args.device), DTYPES[args.dtype]
        info = ENVS[args.env]
        torch.manual_seed(0)
        policy = prepare_for_decode(Policy(self.cfg, info.obs_dim, info.act_dim).to(dev, dtype))
        self.step = make_step(policy, args.mode)
        self.caches = policy.new_caches(1, MAX_EPISODE_LEN)  # every round overwrites it
        self.obs = torch.randn(1, 1, info.obs_dim, dtype=dtype)  # on the CPU, like a sensor
        self.prev_act = torch.zeros(1, 1, info.act_dim, device=dev, dtype=dtype)
        stride = MAX_EPISODE_LEN // args.steps
        self.positions = [torch.tensor([i * stride], device=dev) for i in range(args.steps)]
        self.round_ms: list[float] = []  # mean ms per step, one per measured round
        self.step_ms: list[float] = []  # every step of the measured rounds

    def run_round(self, keep: bool) -> None:
        dev, graphs = torch.device(self.args.device), self.args.mode == "reduce-overhead"
        times = []
        with torch.no_grad():
            for pos in self.positions:
                if graphs:
                    torch.compiler.cudagraph_mark_step_begin()
                sync(dev)
                t = time.perf_counter()
                act = self.step(self.obs.to(dev), self.prev_act, self.caches, pos)
                act_cpu = act.cpu()  # waits for the device
                times.append(time.perf_counter() - t)
                # Feed the action back as the next step's input (a copy: CUDA graphs reuse
                # their output memory on the next replay).
                self.prev_act = act_cpu.to(dev)
        if keep:
            self.round_ms.append(1000 * statistics.fmean(times))
            self.step_ms += [1000 * s for s in times]

    def result(self) -> dict:
        q = statistics.quantiles(self.step_ms, n=10)
        return {
            "model": self.name,
            "config": dataclasses.asdict(self.cfg),
            "params": count_params(self.cfg, self.args.env),
            "sequential_depth": self.cfg.n_layers,
            "step_ms": {
                "median": statistics.median(self.round_ms),
                "min": min(self.round_ms),
                "max": max(self.round_ms),
                "rounds": self.round_ms,
            },
            "step_ms_pct": {"p10": q[0], "p50": statistics.median(self.step_ms), "p90": q[-1]},
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--env", default="halfcheetah", choices=list(ENVS), help="sets obs/act sizes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--dtype", choices=DTYPES, default="fp32")
    ap.add_argument("--mode", choices=["eager", "compile", "reduce-overhead"], default="eager")
    ap.add_argument("--steps", type=int, default=200, help="control steps per round")
    ap.add_argument("--warmup", type=int, default=2, help="discarded rounds")
    ap.add_argument("--rounds", type=int, default=7, help="measured rounds")
    ap.add_argument("--out", default="runs/bench/policy", help="output folder")
    args = ap.parse_args()
    if args.mode == "reduce-overhead" and args.device != "cuda":
        ap.error("reduce-overhead (CUDA graphs) needs --device cuda")

    dev = torch.device(args.device)
    meta = environment(dev, DTYPES[args.dtype], compiled=args.mode != "eager")
    meta |= {"mode": args.mode, "env": args.env, "batch": 1, "steps": args.steps}
    meta |= {"warmup_rounds": args.warmup, "rounds": args.rounds, "depth_impl": "buffered"}
    meta |= {"cpu_threads": torch.get_num_threads()}
    print(json.dumps(meta))
    # One compiled graph per model; fail rather than silently fall back to eager.
    torch._dynamo.config.recompile_limit = 8 * len(args.models)
    torch._dynamo.config.accumulated_recompile_limit = 8 * len(args.models) + 64
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    benches = [Bench(name, args) for name in args.models]
    for r in range(args.warmup + args.rounds):
        for bench in benches:
            bench.run_round(keep=r >= args.warmup)
        print(f"round {r + 1}/{args.warmup + args.rounds} done", flush=True)

    results = [b.result() for b in benches]
    print(f"\n{'model':<10}{'depth':>6}{'params':>8}{'ms/step':>10}{'[min-max]':>18}{'p90':>8}")
    for r in results:
        s = r["step_ms"]
        print(
            f"{r['model']:<10}{r['sequential_depth']:>6}{r['params'] / 1e6:>7.2f}M"
            f"{s['median']:>10.3f}   [{s['min']:6.3f}-{s['max']:6.3f}]"
            f"{r['step_ms_pct']['p90']:>8.3f}"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"{args.device}-{args.dtype}-{args.mode}-{args.env}-{stamp}.json"
    path.write_text(json.dumps({**meta, "results": results}, indent=1) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
