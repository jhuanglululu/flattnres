"""Train a language-model preset with a recipe.

    uv run scripts/train.py --model tiny --recipe smoke
    uv run scripts/train.py --model flat3 --recipe full --seed 0 --resume

See src/flattnres/train.py for the run layout and src/flattnres/presets.py for the presets.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from flattnres.machine import ROOT
from flattnres.presets import MODELS, RECIPES
from flattnres.train import DEPTH_IMPLS, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--recipe", required=True, choices=list(RECIPES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=Path, help="dataset folder (default: the recipe's)")
    p.add_argument("--out", type=Path, help="run folder (default: runs/<model>/<recipe>/<seed>)")
    p.add_argument("--device", help="cuda, cuda:1, mps or cpu (default: best available)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/latest.pt if any")
    p.add_argument("--stop-at", type=int, help="stop after this step; --resume continues")
    p.add_argument("--micro-batch", type=int, help="split each batch to fit memory")
    p.add_argument("--depth-impl", default="reference", choices=DEPTH_IMPLS)
    args = p.parse_args()

    recipe = RECIPES[args.recipe]
    if args.micro_batch:
        recipe = dataclasses.replace(recipe, micro_batch_size=args.micro_batch)
    train(
        MODELS[args.model],
        recipe,
        args.out or ROOT / "runs" / args.model / args.recipe / str(args.seed),
        seed=args.seed,
        data_dir=args.data,
        device=args.device,
        resume=args.resume,
        stop_at=args.stop_at,
        depth_impl=args.depth_impl,
        label=f"{args.model}/{args.recipe}/{args.seed}",
    )


if __name__ == "__main__":
    main()
