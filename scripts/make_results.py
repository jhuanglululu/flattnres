"""Collect raw run logs and benchmark JSON into the tidy CSVs under results/.

    uv run python scripts/make_results.py

Inputs (all local and untracked, under the gitignored runs/; the script fails if one is
missing):

- ``runs/<model>/<recipe>/<seed>/log.jsonl``: LM training logs, recipes ``full`` (1B tokens)
  and ``full-2b`` (2B tokens). ``pilot`` runs are skipped.
- ``runs/bench/cuda-5090/latency*/*.json`` and ``runs/bench/latency/*.json``: outputs of
  scripts/bench_latency.py on the RTX 5090 and the M1 Pro. Only the ``buffered`` depth path
  is kept (``reference`` on eager MPS is a known-slow path). When a model was measured more
  than once on the same device, dtype and mode, the latest file wins; differences of more
  than 5% between files are printed.
- ``runs/bench/cuda-5090/step*.jsonl``: outputs of scripts/bench_step.py (training step time)
  on the 5090. Rows of the removed ``pool`` and ``chunked`` training paths, which older files
  mark in a ``path`` field, are skipped.
- ``runs/control/<env>/<model>/0/{log.jsonl,eval.json}``: control-policy runs.
- ``runs/bench/policy/*.json`` and ``runs/bench/cuda-5090/policy-*/*.json``: outputs of
  scripts/bench_policy.py.

Outputs: results/lm_runs.csv, lm_curves.csv, lm_latency.csv, train_step.csv, control.csv,
control_latency.csv. Every row records the file it came from (relative to the repo root).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BENCH = ROOT / "runs/bench"
LM_RECIPES = ("full", "full-2b")
DTYPE_NAMES = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16", "bf16-autocast": "bf16"}
DUPLICATE_TOLERANCE = 0.05

Row = dict[str, Any]


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def need(paths: list[Path], what: str) -> list[Path]:
    """Sorted ``paths``; raises if there are none."""
    if not paths:
        raise FileNotFoundError(f"no {what} found")
    return sorted(paths)


def read_jsonl(path: Path) -> list[Row]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name: str, rows: list[Row]) -> None:
    if not rows:
        raise ValueError(f"{name}: no rows")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    print(f"wrote results/{name}: {len(rows)} rows")


def schedule_str(model: Row) -> str:
    """The group schedule as ``1-1-2-2``; empty for a plain trunk."""
    schedule = model.get("group_schedule")
    return "-".join(str(g) for g in schedule) if schedule else ""


def n_blocks(model: Row) -> int:
    if model.get("group_schedule"):
        return sum(model["group_schedule"])
    return model["n_layers"] * model.get("groups", 1)


# --- LM runs -------------------------------------------------------------------------------


def lm_runs() -> tuple[list[Row], list[Row]]:
    logs = need(
        [p for r in LM_RECIPES for p in (ROOT / "runs").glob(f"*/{r}/*/log.jsonl")], "LM logs"
    )
    runs, curves = [], []
    for path in logs:
        model_name, recipe, seed = path.parts[-4:-1]
        records = read_jsonl(path)
        metas = [r for r in records if r["type"] == "meta"]
        if len(metas) != 1:
            raise ValueError(f"{rel(path)}: expected one meta record, found {len(metas)}")
        meta, model = metas[0], metas[0]["model"]
        evals = [r for r in records if r["type"] == "eval"]
        train = [r for r in records if r["type"] == "train"]
        final = evals[-1]
        if final["step"] != meta["steps"]:
            raise ValueError(f"{rel(path)}: last eval at step {final['step']} of {meta['steps']}")
        # step_time is the mean over the steps since the previous train record, with eval and
        # checkpoint time left out; the first window includes torch.compile warm-up.
        train_s, prev = 0.0, 0
        for r in train:
            train_s += r["step_time"] * (r["step"] - prev)
            prev = r["step"]
        runs.append(
            {
                "model": model_name,
                "recipe": recipe,
                "seed": int(seed),
                "arch": model["arch"],
                "d_model": model["d_model"],
                "n_heads": model["n_heads"],
                "d_ff": model["d_ff"],
                "groups": model["groups"],
                "group_schedule": schedule_str(model),
                "stem_layers": model.get("stem_layers", 0),
                "n_blocks": n_blocks(model),
                "sequential_depth": model["n_layers"],
                "params": meta["params"],
                "steps": meta["steps"],
                "tokens": final["tokens"],
                "final_val_loss": final["val_loss"],
                "final_val_bpb": final["val_bpb"],
                "train_time_s": train_s,
                "train_tokens_per_s": final["tokens"] / train_s,
                "device_name": meta["device_name"],
                "dtype": DTYPE_NAMES.get(meta["dtype"], meta["dtype"]),
                "compile": meta["compile"],
                "git_commit": meta["git_commit"][:7] + ("-dirty" if meta["git_dirty"] else ""),
                "source": rel(path),
            }
        )
        for r in evals:
            curves.append(
                {
                    "model": model_name,
                    "recipe": recipe,
                    "seed": int(seed),
                    "step": r["step"],
                    "tokens": r["tokens"],
                    "val_loss": r["val_loss"],
                    "val_bpb": r["val_bpb"],
                }
            )
    return runs, curves


# --- latency --------------------------------------------------------------------------------


def dedupe_latest(rows: list[Row], key: tuple[str, ...], values: tuple[str, ...]) -> list[Row]:
    """Keeps the row from the latest file per ``key``; prints >5% disagreements in ``values``."""
    groups: dict[tuple, list[Row]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in key), []).append(row)
    kept = []
    for k, group in groups.items():
        group.sort(key=lambda r: r["_started"])
        latest = group[-1]
        kept.append(latest)
        for old in group[:-1]:
            for value in values:
                diff = old[value] / latest[value] - 1
                if abs(diff) > DUPLICATE_TOLERANCE:
                    print(
                        f"  {'/'.join(map(str, k))} {value}: {old[value]:.3f} in {old['source']}"
                        f" vs {latest[value]:.3f} (kept) in {latest['source']} ({diff:+.0%})"
                    )
    for row in kept:
        del row["_started"]
    return kept


def lm_latency() -> list[Row]:
    files = need(
        list((BENCH / "cuda-5090").glob("latency*/*.json"))
        + list((BENCH / "latency").glob("*.json")),
        "LM latency JSON",
    )
    rows = []
    for path in files:
        d = json.loads(path.read_text())
        if d["depth_impl"] != "buffered":
            continue  # the reference path on eager MPS, kept only to illustrate its slowdown
        for r in d["results"]:
            rows.append(
                {
                    "device": d["device"],
                    "device_name": d["device_name"],
                    "dtype": DTYPE_NAMES.get(d["dtype"], d["dtype"]),
                    "mode": d["mode"],
                    "model": r["model"],
                    "sequential_depth": r["sequential_depth"],
                    "params": r["params"],
                    "batch": d["batch"],
                    "prompt": d["prompt"],
                    "new_tokens": d["new"],
                    "rounds": d["rounds"],
                    "prefill_ms": r["prefill_ms"]["median"],
                    "decode_ms_per_token": r["decode_ms_per_token"]["median"],
                    "decode_ms_min": r["decode_ms_per_token"]["min"],
                    "decode_ms_max": r["decode_ms_per_token"]["max"],
                    "git_commit": d["git_commit"],
                    "source": rel(path),
                    "_started": d["started"],
                }
            )
    print("LM latency, duplicate measurements differing by >5%:")
    key = ("device", "dtype", "mode", "model")
    return dedupe_latest(rows, key, ("decode_ms_per_token", "prefill_ms"))


def train_step() -> list[Row]:
    rows = []
    for path in need(list((BENCH / "cuda-5090").glob("step*.jsonl")), "train step JSONL"):
        for r in read_jsonl(path):
            if r.get("path", "reference") != "reference":
                continue  # pool and chunked were deleted from the code
            rows.append(
                {
                    "device_name": r["device_name"],
                    "dtype": DTYPE_NAMES.get(r["dtype"], r["dtype"]),
                    "mode": "compile" if r["compile"] else "eager",
                    "model": r["model"],
                    "batch": r["batch"],
                    "seq": r["seq"],
                    "step_ms": r["step_ms"],
                    "step_ms_min": r["step_ms_min"],
                    "step_ms_max": r["step_ms_max"],
                    "peak_mb": r["peak_mb"],
                    "source": rel(path),
                }
            )
    return rows


# --- control --------------------------------------------------------------------------------


def control() -> list[Row]:
    evals = need(list((ROOT / "runs/control").glob("*/*/0/eval.json")), "control eval.json")
    rows = []
    for path in evals:
        env, model_name = path.parts[-4:-2]
        log = path.with_name("log.jsonl")
        records = read_jsonl(log)
        meta, model = records[0], records[0]["model"]
        val = [r for r in records if r["type"] == "eval"]
        done = [r for r in records if r["type"] == "done"]
        if not done or val[-1]["step"] != meta["recipe"]["steps"]:
            raise ValueError(f"{rel(log)}: run did not finish")
        e = json.loads(path.read_text())
        rows.append(
            {
                "env": env,
                "model": model_name,
                "arch": model["arch"],
                "d_model": model["d_model"],
                "groups": model["groups"],
                "sequential_depth": model["n_layers"],
                "params": meta["params"],
                "dataset": meta["dataset"],
                "train_steps": meta["recipe"]["steps"],
                "final_val_mse": val[-1]["val_mse"],
                "episodes": e["episodes"],
                "score_d4rl_mean": e["score_d4rl_mean"],
                "score_d4rl_std": e["score_d4rl_std"],
                "score_dataset_mean": e["score_dataset_mean"],
                "score_dataset_std": e["score_dataset_std"],
                "return_mean": e["return_mean"],
                "return_std": e["return_std"],
                "eval_device": e["device"],
                "eval_policy_step_ms": e["rollout_step_ms_median"],
                "train_device_name": meta["device_name"],
                "train_wall_s": done[-1]["wall_s"],
                "seed": meta["seed"],
                "source": rel(path),
            }
        )
    return rows


def control_latency() -> list[Row]:
    files = need(
        list((BENCH / "policy").glob("*.json"))
        + list((BENCH / "cuda-5090").glob("policy-*/*.json")),
        "policy latency JSON",
    )
    rows = []
    for path in files:
        d = json.loads(path.read_text())
        for r in d["results"]:
            rows.append(
                {
                    "device": d["device"],
                    "device_name": d["device_name"],
                    "dtype": DTYPE_NAMES.get(d["dtype"], d["dtype"]),
                    "mode": d["mode"],
                    "model": r["model"],
                    "env": d["env"],
                    "sequential_depth": r["sequential_depth"],
                    "params": r["params"],
                    "rounds": d["rounds"],
                    "step_ms": r["step_ms"]["median"],
                    "step_ms_min": r["step_ms"]["min"],
                    "step_ms_max": r["step_ms"]["max"],
                    "source": rel(path),
                    "_started": d["time"],
                }
            )
    print("Policy latency, duplicate measurements differing by >5%:")
    return dedupe_latest(rows, ("device", "dtype", "mode", "model"), ("step_ms",))


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    runs, curves = lm_runs()
    write_csv("lm_runs.csv", runs)
    write_csv("lm_curves.csv", curves)
    write_csv("lm_latency.csv", lm_latency())
    write_csv("train_step.csv", train_step())
    write_csv("control.csv", control())
    write_csv("control_latency.csv", control_latency())


if __name__ == "__main__":
    main()
