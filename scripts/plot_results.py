"""Draw the figures in assets/ from the CSVs in results/.

    uv run python scripts/plot_results.py

Reads only results/*.csv (written by scripts/make_results.py) and writes each figure as SVG
and PNG:

- fig1_quality_vs_latency: final val loss at 1B tokens against batch-1 decode latency on the
  RTX 5090 (bf16, CUDA graphs).
- fig2_gap_over_training: flat minus wide val loss over training for the iso-latency pairs.
- fig3_latency_by_setting: decode latency of a few models on each device and mode.
- fig4_control: control-policy score and per-step latency.

Colors: flat trunks in blue, same-params wide baselines in orange, the other baselines in
gray. Shape separates the subfamilies (plain flat vs hybrid, 24-block vs shallow baseline).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

# Light theme, from the dataviz reference palette.
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE_FAINT, ORANGE_FAINT = "#9dc8f7", "#f9b894"

GPU = "NVIDIA GeForce RTX 5090"
FLAT = ["flat2", "flat3", "flat4", "flat6", "flat12"]
HYBRID = ["flat-grow", "flat-stem"]
WIDE = ["wide-4", "wide-6", "wide-8", "wide-10", "wide-12", "wide-18"]
SHALLOW = ["baseline-4", "baseline-6", "baseline-8"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "svg.fonttype": "none",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }
)


def read(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/make_results.py first")
    with path.open() as f:
        return list(csv.DictReader(f))


def style(model: str) -> tuple[str, str]:
    """(color, marker) of a model's family."""
    if model in FLAT:
        return BLUE, "o"
    if model in HYBRID:
        return BLUE, "D"
    if model in WIDE:
        return ORANGE, "s"
    if model in SHALLOW:
        return GRAY, "^"
    return GRAY, "o"  # the 24-block baseline


def dot(ax: Axes, x: float, y: float, model: str, size: float = 7.0, **kw) -> None:
    color, marker = style(model)
    ax.plot(x, y, marker=marker, ms=size, color=color, mec=SURFACE, mew=1.5, ls="", **kw)


def save(fig: Figure, name: str) -> None:
    ASSETS.mkdir(exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"wrote assets/{name}.svg and .png")


def note(fig: Figure, text: str, y: float = -0.01) -> None:
    fig.text(0.01, y, text, ha="left", va="top", color=INK2, fontsize=8)


def final_losses() -> dict[str, list[float]]:
    """Final val loss of each 1B-token run, per model (one entry per seed)."""
    losses: dict[str, list[float]] = defaultdict(list)
    for r in read("lm_runs.csv"):
        if r["recipe"] == "full":
            losses[r["model"]].append(float(r["final_val_loss"]))
    return losses


def lm_decode(device: str, dtype: str, mode: str) -> dict[str, float]:
    return {
        r["model"]: float(r["decode_ms_per_token"])
        for r in read("lm_latency.csv")
        if (r["device"], r["dtype"], r["mode"]) == (device, dtype, mode)
    }


# --- Fig 1 ----------------------------------------------------------------------------------

# Label offsets in points for the zoomed panel, chosen by eye to avoid collisions.
ZOOM_LABELS = {
    "baseline": (7, 0, "left"),
    "flat2": (-8, -2, "right"),
    "wide-18": (8, 0, "left"),
    "flat-grow": (-8, -4, "right"),
    "wide-12": (8, 0, "left"),
    "flat3": (8, 0, "left"),
    "flat-stem": (8, 3, "left"),
    "wide-10": (-8, 0, "right"),
    "flat4": (-8, 0, "right"),
    "wide-8": (8, -4, "left"),
    "flat6": (-8, 0, "right"),
    "wide-6": (8, 0, "left"),
}
OVERVIEW_LABELS = {
    "flat12": (7, 0, "left"),
    "wide-4": (-7, -3, "right"),
    "baseline-4": (-7, 3, "right"),
    "baseline-6": (7, -2, "left"),
    "baseline-8": (7, 0, "left"),
    "baseline": (0, 9, "center"),
}
ZOOM = (0.25, 0.75, 2.895, 3.04)


def fig1() -> None:
    losses = final_losses()
    lat = lm_decode("cuda", "bf16", "reduce-overhead")
    models = FLAT + HYBRID + WIDE + ["baseline"] + SHALLOW
    missing = [m for m in models if m not in lat or m not in losses]
    if missing:
        raise ValueError(f"fig1: no latency or loss for {missing}")

    fig, (ax0, ax1) = plt.subplots(
        1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1.5], "wspace": 0.22}
    )
    for ax in (ax0, ax1):
        for family in (FLAT, WIDE, SHALLOW):
            xs = sorted((lat[m], mean(losses[m])) for m in family)
            ax.plot(*zip(*xs, strict=True), color=style(family[0])[0], lw=1.2, alpha=0.5)
        for m in models:
            ys = losses[m]
            if len(ys) > 1:
                for y in ys:
                    ax.plot(lat[m], y, marker="_", ms=7, mew=1.2, color=style(m)[0], ls="")
            dot(ax, lat[m], mean(ys), m, zorder=4 if m in HYBRID else 3)

    x0, x1, y0, y1 = ZOOM
    ax0.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=0.8))
    ax0.annotate("zoomed at right", (x1, y1), xytext=(-3, -3), textcoords="offset points",
                 color=INK2, fontsize=7.5, ha="right", va="top")  # fmt: skip
    for m, (dx, dy, ha) in OVERVIEW_LABELS.items():
        ax0.annotate(m, (lat[m], mean(losses[m])), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=8)  # fmt: skip
    ax0.set_title("All 1B-token runs")
    ax0.set_xlim(0.18, 0.78)
    ax0.set_ylim(2.87, 3.42)

    for m, (dx, dy, ha) in ZOOM_LABELS.items():
        ax1.annotate(m, (lat[m], mean(losses[m])), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center", fontsize=8)  # fmt: skip
    ax1.set_title("Zoom: the region where flat and wide compete")
    ax1.set_xlim(x0, x1)
    ax1.set_ylim(y0, y1)
    fig.supxlabel(
        "decode latency, ms/token (RTX 5090, bf16, CUDA graphs, batch 1)",
        y=0.0,
        fontsize=9,
        color=INK2,
    )
    ax0.set_ylabel("final val loss (1B tokens)")

    handles = [
        plt.Line2D([], [], marker=mk, color=c, mec=SURFACE, mew=1.5, ms=7, ls="", label=lab)
        for c, mk, lab in [
            (BLUE, "o", "flat (G = 2, 3, 4, 6, 12 groups)"),
            (BLUE, "D", "flat hybrids (grow, stem)"),
            (ORANGE, "s", "wide baseline, same params"),
            (GRAY, "o", "24-block baseline"),
            (GRAY, "^", "shallow baseline, same width"),
        ]
    ]
    handles.append(
        plt.Line2D([], [], marker="_", color=INK2, ms=7, mew=1.2, ls="", label="each seed")
    )
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.03), handletextpad=0.3, columnspacing=1.2)  # fmt: skip
    note(
        fig,
        "Lower left is better. Points are the seed mean (2 seeds for flat2, flat-grow, wide-12,"
        " wide-18; dashes mark each seed), else seed 0. ~44M params except the shallow baselines"
        " (11-17M).",
        y=-0.03,
    )
    save(fig, "fig1_quality_vs_latency")


# --- Fig 2 ----------------------------------------------------------------------------------

PAIRS = [
    ("flat2", "wide-18", "full"),
    ("flat-grow", "wide-12", "full"),
    ("flat3", "wide-12", "full"),
    ("flat4", "wide-8", "full"),
    ("flat6", "wide-6", "full"),
    ("flat-grow", "wide-12", "full-2b"),
]
GAP_FROM_TOKENS = 128e6  # earlier evals swing by up to 0.19 and would set the scale


def fig2() -> None:
    curves: dict[tuple[str, str], dict[int, dict[int, float]]] = defaultdict(dict)
    for r in read("lm_curves.csv"):
        seeds = curves[(r["model"], r["recipe"])]
        seeds.setdefault(int(r["seed"]), {})[int(r["tokens"])] = float(r["val_loss"])
    lat = lm_decode("cuda", "bf16", "reduce-overhead")

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.08)
    for ax, (flat, wide, recipe) in zip(axes.flat, PAIRS, strict=True):
        f, w = curves[(flat, recipe)], curves[(wide, recipe)]
        if not f or not w:
            raise ValueError(f"fig2: missing curves for {flat} or {wide} ({recipe})")
        tokens = [t for t in sorted(next(iter(f.values()))) if t >= GAP_FROM_TOKENS]
        x = [t / 1e9 for t in tokens]
        for s in sorted(set(f) & set(w)) if len(f) > 1 and len(w) > 1 else []:
            gap = [f[s][t] - w[s][t] for t in tokens]
            ax.plot(x, gap, color=BLUE_FAINT, lw=1)
        gap = [mean(c[t] for c in f.values()) - mean(c[t] for c in w.values()) for t in tokens]
        ax.axhline(0, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=1)
        ax.plot(x, gap, color=BLUE, lw=2)
        ax.plot(x[-1], gap[-1], "o", ms=6, color=BLUE, mec=SURFACE, mew=1.5)
        ax.annotate(f"{gap[-1]:+.4f}", (x[-1], gap[-1]), xytext=(0, 9 if gap[-1] > 0 else -11),
                    textcoords="offset points", ha="right", va="center", fontsize=8)  # fmt: skip
        n = f"{len(f)} vs {len(w)} seeds" if len(f) > 1 or len(w) > 1 else "1 seed"
        budget = "2B tokens" if recipe == "full-2b" else "1B tokens"
        ax.set_title(f"{flat} − {wide}", pad=14)
        ax.text(0, 1.02, f"{lat[flat]:.2f} vs {lat[wide]:.2f} ms/token · {budget} · {n}",
                transform=ax.transAxes, color=INK2, fontsize=7.5, va="bottom")  # fmt: skip
        ax.set_xlim(0, 2.05 if recipe == "full-2b" else 1.03)
        ax.set_ylim(-0.03, 0.03)
    for ax in axes[1]:
        ax.set_xlabel("training tokens (billions)")
    for ax in axes[:, 0]:
        ax.set_ylabel("val loss gap, flat − wide")
    ax = axes[0, 0]
    ax.text(0.04, 0.95, "wide better", transform=ax.transAxes, color=INK2, fontsize=8, va="top")
    ax.text(0.04, 0.05, "flat better", transform=ax.transAxes, color=INK2, fontsize=8)
    note(
        fig,
        "Pairs are matched on decode latency (RTX 5090, bf16, CUDA graphs) and params. Gap of"
        " seed means; faint lines are per-seed gaps where both sides have 2 seeds. Shown from"
        " 131M tokens on\n(flat6 enters from above the scale). The 2B run has its own LR"
        " schedule, so it is not the 1B run extended. flat12 − wide-4 (+0.28 at 1B) is far off"
        " this scale\nand omitted.",
        y=0.02,
    )
    save(fig, "fig2_gap_over_training")


# --- Fig 3 ----------------------------------------------------------------------------------

SETTINGS = [
    ("cpu", "fp32", "eager", "M1 Pro CPU\nfp32 eager"),
    ("mps", "fp32", "eager", "M1 Pro GPU (MPS)\nfp32 eager"),
    ("cuda", "bf16", "eager", "RTX 5090\nbf16 eager"),
    ("cuda", "bf16", "compile", "RTX 5090\nbf16 compile"),
    ("cuda", "bf16", "reduce-overhead", "RTX 5090\nbf16 CUDA graphs"),
]
FIG3_MODELS = ["baseline", "flat3", "flat-grow", "wide-8", "wide-12"]
FIG3_DEPTH = {"baseline": 24, "flat3": 8, "flat-grow": 8, "wide-8": 8, "wide-12": 12}


def dot_panels(axes, rows: list[str], labels: list[str], panels, unit: str) -> None:
    """One dot per row and panel; panels is a list of (title, {row: value})."""
    ys = list(range(len(rows)))[::-1]
    for ax, (title, values) in zip(axes, panels, strict=True):
        top = max(values.values())
        for y, m in zip(ys, rows, strict=True):
            if m not in values:
                ax.text(top * 0.03, y, "not measured", color=INK2, fontsize=7.5, va="center")
                continue
            v = values[m]
            ax.plot([0, v], [y, y], color=GRID, lw=2, zorder=1)
            dot(ax, v, y, m)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8)  # fmt: skip
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0, top * 1.35)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(unit)
        ax.set_yticks(ys, labels if ax is axes[0] else [])


def fig3() -> None:
    panels = []
    for device, dtype, mode, title in SETTINGS:
        lat = lm_decode(device, dtype, mode)
        panels.append((title, {m: lat[m] for m in FIG3_MODELS if m in lat}))
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(10, 2.9))
    fig.subplots_adjust(wspace=0.12)
    labels = [f"{m} · depth {FIG3_DEPTH[m]}" for m in FIG3_MODELS]
    dot_panels(axes, FIG3_MODELS, labels, panels, "decode ms/token")
    note(
        fig,
        "Batch 1, 128-token prompt, 256 new tokens; median of 5-7 rounds. Each panel has its own"
        " scale. All models ~44M params. Flat uses the fixed-shape decode path (buffered).",
        y=-0.07,
    )
    save(fig, "fig3_latency_by_setting")


# --- Fig 4 ----------------------------------------------------------------------------------

CONTROL_MODELS = ["baseline", "flat3", "wide-8", "flat6", "wide-4"]
CONTROL_SETTINGS = [
    ("cpu", "fp32", "eager", "M1 Pro CPU, fp32 eager"),
    ("mps", "fp32", "eager", "M1 Pro MPS, fp32 eager"),
    ("cuda", "bf16", "eager", "RTX 5090, bf16 eager"),
    ("cuda", "bf16", "reduce-overhead", "RTX 5090, CUDA graphs"),
]


def fig4() -> None:
    control = read("control.csv")
    latency = read("control_latency.csv")
    depth = {r["model"]: r["sequential_depth"] for r in control}
    labels = [f"{m} · depth {depth[m]}" for m in CONTROL_MODELS]
    envs = sorted({r["env"] for r in control})

    fig = plt.figure(figsize=(10, 5.4))
    grid = fig.add_gridspec(2, 12, hspace=0.75, wspace=0.6)
    top = [fig.add_subplot(grid[0, 4 * i : 4 * i + 4]) for i in range(3)]
    bottom = [fig.add_subplot(grid[1, 3 * i : 3 * i + 3]) for i in range(4)]

    ys = list(range(len(CONTROL_MODELS)))[::-1]
    for ax, env in zip(top, envs, strict=True):
        rows = {r["model"]: r for r in control if r["env"] == env}
        for y, m in zip(ys, CONTROL_MODELS, strict=True):
            mu, sd = float(rows[m]["score_d4rl_mean"]), float(rows[m]["score_d4rl_std"])
            ax.plot([mu - sd, mu + sd], [y, y], color=style(m)[0], lw=1.2, alpha=0.6)
            dot(ax, mu, y, m)
            ax.annotate(f"{mu:.1f}", (mu, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5)  # fmt: skip
        ax.set_title(f"{env}: D4RL-normalized score", fontsize=8.5)
        ax.set_ylim(-0.6, len(ys) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_yticks(ys, labels if ax is top[0] else [])
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.1)

    panels = []
    for device, dtype, mode, title in CONTROL_SETTINGS:
        values = {
            r["model"]: float(r["step_ms"])
            for r in latency
            if (r["device"], r["dtype"], r["mode"]) == (device, dtype, mode)
        }
        panels.append((title, values))
    dot_panels(bottom, CONTROL_MODELS, labels, panels, "ms per control step")
    note(
        fig,
        "Behavior cloning on Minari MuJoCo expert data, ~9.9M params, seed 0. Score: mean ± std"
        " over 10 evaluation episodes. Latency: one batch-1 policy step\n(observation in, action"
        " back on the CPU), median of 11 rounds, measured with the halfcheetah shapes.",
        y=0.0,
    )
    save(fig, "fig4_control")


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    fig1()
    fig2()
    fig3()
    fig4()


if __name__ == "__main__":
    main()
