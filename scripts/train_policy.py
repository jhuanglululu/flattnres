"""Train a policy preset by behavior cloning, then score it in the simulator.

    uv run scripts/train_policy.py --env halfcheetah --model baseline --recipe smoke
    uv run scripts/train_policy.py --env halfcheetah --model flat3 --recipe full --seed 0

See src/flattnres/control/train.py for the run layout and control/presets.py for the presets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flattnres.control.data import ENVS
from flattnres.control.presets import MODELS, RECIPES
from flattnres.control.rollout import evaluate, summary
from flattnres.control.train import train, write_json
from flattnres.machine import ROOT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--env", required=True, choices=list(ENVS))
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--recipe", required=True, choices=list(RECIPES))
    p.add_argument("--quality", default="expert", help="dataset: expert, medium or simple")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="default: runs/control/<env>/<model>/<seed>")
    p.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    p.add_argument("--episodes", type=int, default=10, help="simulator episodes; 0 skips")
    args = p.parse_args()

    out = args.out or ROOT / "runs" / "control" / args.env / args.model / str(args.seed)
    policy = train(
        MODELS[args.model],
        RECIPES[args.recipe],
        args.env,
        out,
        seed=args.seed,
        quality=args.quality,
        device=args.device,
        label=f"{args.env}/{args.model}/{args.recipe}/{args.seed}",
    )
    if args.episodes:
        result = evaluate(policy.cpu(), args.env, args.episodes, args.quality)
        write_json({"device": "cpu", **result}, out / "eval.json")
        print(summary(result))


if __name__ == "__main__":
    main()
