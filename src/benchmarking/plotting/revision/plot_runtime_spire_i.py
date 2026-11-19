"""SPIRE-I speedup over SPIRE for narrowing alpha intervals.

  rank 0  full interval [0, 1]              100 %  SPIRE (ocean_r3 / dimacs_r3)
  rank 1  [median - IQR/2, median + IQR/2]  ~50 %  alpha_r3_iqr
  rank 2  [median - IQR/4, median + IQR/4]  ~25 %  alpha_r3_iqr2
  rank 3  [median - IQR/8, median + IQR/8]  ~12 %  alpha_r3

speedup = median query time (runtime_ms) of rank 0 / that of rank r, on the
queries present in every kept rank; one line per k = 5, 10, 20. Rank 0 is
SPIRE, which computes the same full skyline as SPIRE-I on [0, 1]. Degenerate
(near-zero-width) intervals are dropped; on the road networks this removes
k = 2, where the alpha borders have IQR = 0. The median / min / max speedup
per rank is printed. Two figures: the speedup pooled over all graphs
(plot_pooled) and the total time of SPIRE and SPIRE-I on NY, COL and NW for
k = 5 and 20 (plot_time, the paper figure). --panels also writes one panel
per graph, --all one panel per graph for every graph.

Usage:  python src/benchmarking/plotting/revision/plot_runtime_spire_i.py [--panels] [--all]
Output: data/plots/revision/runtime_spire_i_time.pdf, legend_runtime_spire_i_time.pdf,
        runtime_spire_i_speedup.pdf, legend_runtime_spire_i.pdf
"""
import argparse
import sys
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.experiment_r1 import ALPHA_WIDTHS
from benchmarking.plotting.style import (
    COL_WIDTH_IN,
    TICK_SIZE,
    apply_base_style,
    save_legend_figure,
)
from benchmarking.plotting.revision.common import (
    DIMACS_GRAPHS,
    GRAPH_LABELS,
    OCEAN_GRAPHS,
    OUTPUT_DIR,
    load_experiment,
    load_main,
)

PANEL_GRAPHS = ["atlantic_5", "dimacs_ny", "dimacs_fla"]
ALL_GRAPHS = [g for g in OCEAN_GRAPHS if g != "atlantic_4"] + DIMACS_GRAPHS

K_VALUES = [5, 10, 20]
N_RANKS = 4
RANK_EXPERIMENTS = {  # rank -> experiment folder of the SPIRE-I runs (rank 0 = SPIRE)
    1: ALPHA_WIDTHS["iqr"][1],
    2: ALPHA_WIDTHS["iqr2"][1],
    3: ALPHA_WIDTHS["iqr4"][1],
}
RANK_LABELS = ["100%", "≈50%", "≈25%", "≈12%"]

K_MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

MIN_ROWS_PER_INTERVAL = 20   # skip (graph, k, rank) with too little data
MIN_NARROW_WIDTH = 1e-5      # skip degenerate zero-width intervals (IQR = 0)

FIG_HEIGHT_IN = 1.4


def load_ranks() -> pd.DataFrame:
    """SPIRE rows (rank 0) and SPIRE-I rows of every width (ranks 1-3)."""
    main = load_main()
    frames = [main[main["algorithm"] == "spire"].assign(rank=0)]
    for rank, experiment_id in RANK_EXPERIMENTS.items():
        df = load_experiment(experiment_id)
        df = df[(df["algorithm"] == "spire_given_alpha")
                & (df["alpha_upper"] - df["alpha_lower"] >= MIN_NARROW_WIDTH)]
        frames.append(df.assign(rank=rank))
    df = pd.concat(frames, ignore_index=True)
    return df[df["graph_key"].isin(ALL_GRAPHS) & df["k"].isin(K_VALUES)]


def _speedup_points(kgrp: pd.DataFrame) -> list[tuple[int, float, int]] | None:
    """[(rank, speedup, n queries), ...] for one (graph, k), or None without
    the full-interval anchor or a second rank."""
    counts = kgrp.groupby("rank").size()
    ranks = [r for r in range(N_RANKS) if counts.get(r, 0) >= MIN_ROWS_PER_INTERVAL]
    if 0 not in ranks or len(ranks) < 2:
        return None
    sub = kgrp[kgrp["rank"].isin(ranks)]
    key = ["sampling_id", "source", "target"]
    fair = sub[sub.groupby(key)["rank"].transform("nunique") == len(ranks)]
    n = fair[fair["rank"] == 0].shape[0]
    if n < MIN_ROWS_PER_INTERVAL:
        return None
    # median over the queries of each sample, then over the samples
    medians = {r: g.groupby("sampling_id")["runtime_ms"].median().median() for r, g in fair.groupby("rank")}
    return [(r, medians[0] / medians[r], n) for r in ranks]


def build_aggregated() -> tuple[dict, list[int]]:
    """({graph_key: {k: [(rank, speedup, n), ...]}}, sorted k values with data)."""
    df = load_ranks()
    result: dict = {}
    k_seen: set[int] = set()
    for graph_key in ALL_GRAPHS:
        result[graph_key] = {}
        for k, kgrp in df[df["graph_key"] == graph_key].groupby("k"):
            pts = _speedup_points(kgrp)
            if pts is None:
                continue
            result[graph_key][int(k)] = pts
            k_seen.add(int(k))
            print(f"  {GRAPH_LABELS[graph_key]:<10} k={int(k):>2}  n={pts[0][2]:>3}  " + "  ".join(
                f"{RANK_LABELS[r]}: {s:5.1f}x" for r, s, _ in pts))
    return result, sorted(k_seen)


def print_summary(result: dict) -> None:
    """Print the median / min / max speedup per rank over all (graph, k)."""
    for rank in range(1, N_RANKS):
        vals = [(s, g, k) for g, by_k in result.items() for k, pts in by_k.items() for r, s, _ in pts if r == rank]
        if not vals:
            continue
        sp = np.array([v[0] for v in vals])
        lo, hi = min(vals), max(vals)
        print(f"  {RANK_LABELS[rank]:>5}: median {np.median(sp):.1f}x over {len(vals)} (graph, k), "
              f"min {lo[0]:.1f}x ({GRAPH_LABELS[lo[1]]}, k={lo[2]}), max {hi[0]:.1f}x ({GRAPH_LABELS[hi[1]]}, k={hi[2]})")


def plot(result: dict, k_sorted: list[int], graphs: list[str], ncols: int) -> tuple[plt.Figure, list]:
    apply_base_style()
    nrows = -(-len(graphs) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(COL_WIDTH_IN * 1.15 * ncols / 3, FIG_HEIGHT_IN * nrows),
        squeeze=False,
        sharey=False,
    )

    palette = cm.viridis(np.linspace(0.1, 0.85, max(len(k_sorted), 1)))
    k_color = {k: palette[i] for i, k in enumerate(k_sorted)}
    k_marker = {k: K_MARKERS[i % len(K_MARKERS)] for i, k in enumerate(k_sorted)}
    legend_handles: dict[int, object] = {}

    for idx, graph_key in enumerate(graphs):
        ax = axes[idx // ncols][idx % ncols]
        ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--", alpha=0.7, zorder=0)
        for k in k_sorted:
            pts = result.get(graph_key, {}).get(k)
            if pts is None:
                continue
            (line,) = ax.plot([r for r, _, _ in pts], [s for _, s, _ in pts],
                              color=k_color[k], marker=k_marker[k], linestyle="solid", clip_on=False)
            legend_handles.setdefault(k, line)
        ax.set_title(GRAPH_LABELS[graph_key])
        ax.set_xticks(range(N_RANKS))
        ax.set_xticklabels(RANK_LABELS, rotation=20, ha="right")
        ax.set_xlim(-0.3, N_RANKS - 0.7)
        # integer ticks that always include 1x, without crowding it
        y_min, y_max = ax.get_ylim()
        ticks = MaxNLocator(nbins=3, integer=True, steps=[1, 2, 5, 10]).tick_values(1, y_max)
        ticks = [t for t in ticks if t <= y_max and (t == 1 or t - 1 >= 0.15 * (y_max - y_min))]
        ax.set_yticks(sorted({1, *ticks}))
        ax.set_ylim(y_min, y_max)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        if idx % ncols == 0:
            ax.set_ylabel("speedup vs.\nfull interval")
    for idx in range(len(graphs), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    legend_items = [(legend_handles[k], f"$k = {k}$") for k in k_sorted if k in legend_handles]
    fig.tight_layout(rect=[0, 0.01, 1, 1])
    fig.supxlabel("share of alpha borders covered (by interval design)", fontsize=TICK_SIZE, y=0.01)
    return fig, legend_items


def plot_pooled(result: dict, k_sorted: list[int]) -> tuple[plt.Figure, list]:
    """One panel over ALL_GRAPHS: per k the median speedup over the graphs
    (line) and the inter-quartile range across graphs (shaded)."""
    apply_base_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH_IN, FIG_HEIGHT_IN + 0.3))
    palette = cm.viridis(np.linspace(0.1, 0.85, max(len(k_sorted), 1)))
    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--", alpha=0.7, zorder=0)
    legend_items = []
    for i, k in enumerate(k_sorted):
        per_rank: dict[int, list[float]] = {}
        for graph_key in ALL_GRAPHS:
            for r, s, _ in result.get(graph_key, {}).get(k) or []:
                per_rank.setdefault(r, []).append(s)
        ranks = sorted(per_rank)
        med = [np.median(per_rank[r]) for r in ranks]
        ax.fill_between(ranks, [np.quantile(per_rank[r], 0.25) for r in ranks],
                        [np.quantile(per_rank[r], 0.75) for r in ranks],
                        color=palette[i], alpha=0.15, linewidth=0)
        (line,) = ax.plot(ranks, med, color=palette[i], marker=K_MARKERS[i % len(K_MARKERS)],
                          linestyle="solid", clip_on=False)
        legend_items.append((line, f"$k = {k}$"))
        print(f"  pooled k={k:>2}: " + "  ".join(
            f"{RANK_LABELS[r]}: {m:4.1f}x (n={len(per_rank[r])})" for r, m in zip(ranks, med)))
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks(range(N_RANKS))
    ax.set_xticklabels(RANK_LABELS)
    ax.set_xlim(-0.2, N_RANKS - 0.8)
    ax.set_ylabel("speedup vs.\nfull interval")
    ax.set_xlabel("share of alpha borders covered (by interval design)", fontsize=TICK_SIZE)
    fig.tight_layout()
    return fig, legend_items


TIME_GRAPHS = ["dimacs_ny", "dimacs_col", "dimacs_nw"]  # by |V|
TIME_K_STYLE = {5: ("#0072B2", "o"), 20: ("#E69F00", "^")}  # Okabe-Ito, distinct in grayscale


def _time_points(kgrp: pd.DataFrame) -> list[tuple[int, float]] | None:
    """[(rank, median query time in s), ...] on the queries every rank completed."""
    pts = _speedup_points(kgrp)
    if pts is None:
        return None
    ranks = [r for r, _, _ in pts]
    key = ["sampling_id", "source", "target"]
    sub = kgrp[kgrp["rank"].isin(ranks)]
    fair = sub[sub.groupby(key)["rank"].transform("nunique") == len(ranks)]
    return [(r, g.groupby("sampling_id")["runtime_ms"].median().median() / 1000) for r, g in fair.groupby("rank")]


def _spaced_log_ticks(ax, lo: float, hi: float, min_frac: float = 0.17) -> None:
    """1-2-5 ticks in [lo, hi]: decades first, others only if min_frac of the axis away from every kept tick."""
    span = np.log10(hi / lo)
    cands = [m * 10.0 ** e for e in range(-1, 7) for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    kept = [t for t in cands if float(np.log10(t)).is_integer()]
    for t in sorted((t for t in cands if t not in kept), key=lambda t: (f"{t:g}"[0] != "2", t)):
        if all(abs(np.log10(t / q)) / span >= min_frac for q in kept):
            kept.append(t)
    ax.set_yticks(sorted(kept))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))


def plot_time(graphs: list[str]) -> tuple[plt.Figure, list]:
    """One panel per graph: SPIRE as a dashed constant line, SPIRE-I (solid)
    from SPIRE's full-interval point at 100 % over the three narrowed bands;
    median total time in seconds on a log axis; k = 5 and 20."""
    apply_base_style()
    df = load_ranks()
    fig, axes = plt.subplots(1, len(graphs), figsize=(COL_WIDTH_IN * 1.12, 1.25))
    legend_items: dict[str, object] = {}
    for ax, graph_key in zip(axes, graphs):
        times = []
        for k, (color, marker) in TIME_K_STYLE.items():
            pts = _time_points(df[(df["graph_key"] == graph_key) & (df["k"] == k)])
            if pts is None or pts[0][0] != 0:
                continue
            ranks, t = [r for r, _ in pts], [s for _, s in pts]
            print(f"  {GRAPH_LABELS[graph_key]:<10} k={k:>2}  " + "  ".join(
                f"{RANK_LABELS[r]}: {s:8.1f}s" for r, s in pts))
            spire = ax.axhline(t[0], color=color, linestyle=(0, (3, 2)), linewidth=0.9, zorder=2)
            # SPIRE-I starts at SPIRE's full-interval point (solid marker at 100 %)
            (spire_i,) = ax.plot(ranks, t, color=color, marker=marker, linestyle="solid",
                                 clip_on=False, zorder=3)
            legend_items.setdefault(f"SPIRE, $k = {k}$", spire)
            legend_items.setdefault(f"SPIRE-I, $k = {k}$", spire_i)
            times += t
        ax.set_yscale("log")
        lo, hi = min(times) * 0.75, max(times) * 1.3
        ax.set_ylim(lo, hi)
        _spaced_log_ticks(ax, lo, hi)
        ax.set_xticks(range(N_RANKS))
        ax.set_xticklabels(["100", "50", "25", "12"])
        ax.set_xlim(-0.3, N_RANKS - 0.7)
        ax.set_title(GRAPH_LABELS[graph_key], pad=3)
    axes[0].set_ylabel("total time (s)")
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=0.6)
    fig.text(0.5, 0.0, "approx. share of alpha borders covered by the interval (%)",
             ha="center", va="bottom", fontsize=TICK_SIZE)
    order = [f"{m}, $k = {k}$" for k in TIME_K_STYLE for m in ("SPIRE", "SPIRE-I")]
    return fig, [(legend_items[label], label) for label in order if label in legend_items]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="also write the variant with every graph")
    parser.add_argument("--panels", action="store_true", help="also write the per-graph panels")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result, k_sorted = build_aggregated()
    if not k_sorted:
        print("No data — skipping")
        return
    print("\nAll graphs and k:")
    print_summary(result)
    print(f"\nPanels {', '.join(GRAPH_LABELS[g] for g in PANEL_GRAPHS)}:")
    print_summary({g: result[g] for g in PANEL_GRAPHS})

    # speedup pooled over all graphs, see plot_pooled
    fig, legend_items = plot_pooled(result, k_sorted)
    fig.savefig(OUTPUT_DIR / "runtime_spire_i_speedup.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_DIR / 'runtime_spire_i_speedup.pdf'}")
    save_legend_figure(legend_items, OUTPUT_DIR / "legend_runtime_spire_i.pdf")

    # paper figure: total time on NY, COL and NW, see plot_time
    print("\nQuery time (paper figure):")
    fig, legend_items = plot_time(TIME_GRAPHS)
    fig.savefig(OUTPUT_DIR / "runtime_spire_i_time.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_DIR / 'runtime_spire_i_time.pdf'}")
    save_legend_figure(legend_items, OUTPUT_DIR / "legend_runtime_spire_i_time.pdf")

    variants = [(PANEL_GRAPHS, 3, "runtime_spire_i_speedup_panels.pdf")] if args.panels else []
    if args.all:
        variants.append((ALL_GRAPHS, 4, "runtime_spire_i_speedup_all.pdf"))
    for graphs, ncols, name in variants:
        fig, legend_items = plot(result, k_sorted, graphs, ncols)
        fig.savefig(OUTPUT_DIR / name, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {OUTPUT_DIR / name}")


if __name__ == "__main__":
    main()
