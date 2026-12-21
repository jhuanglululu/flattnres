"""Score trained policies in the simulator: batch-1 rollouts from fixed seeds.

    uv run scripts/eval_policy.py runs/control/halfcheetah/*/0 --episodes 10

Writes ``eval.json`` into each run directory (see src/flattnres/control/rollout.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flattnres.control.rollout import evaluate, summary
from flattnres.control.train import load_policy, write_json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+", type=Path, help="run directories holding final.pt")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--device", default="cpu", help="where the policy runs (env is CPU)")
    args = p.parse_args()

    for run in args.runs:
        policy, saved = load_policy(run / "final.pt", args.device)
        result = evaluate(policy, saved["env"], args.episodes, saved["quality"])
        write_json({"device": args.device, **result}, run / "eval.json")
        print(f"{run}: {summary(result)}", flush=True)


if __name__ == "__main__":
    main()
