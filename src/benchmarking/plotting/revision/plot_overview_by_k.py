"""Median total runtime per graph and k at one hop bucket.

One panel per k (2, 5, 10, 20), one bar per algorithm (BLRSC, SPIRE, SPIRE-E)
and graph (DIMACS road networks and Atlantic 5), at each graph's 40 % diameter
hop bucket. By default only queries completed by all three algorithms are used.

Input:  ocean_r3, dimacs_r3
Usage:  python src/benchmarking/plotting/revision/plot_overview_by_k.py [--all-queries]
Output: data/plots/revision/overview_by_k.pdf, legend_overview_by_k.pdf
"""

import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.loader import median_over_samples
from benchmarking.plotting.style import (
    ALGO_COLORS,
    ALGO_HATCHES,
    ALGO_LABELS,
    BAR_EDGE_LINEWIDTH,
    FULL_WIDTH_IN,
    TICK_SIZE,
    apply_base_style,
    configure_log_yticks,
    save_legend_figure,
)
from benchmarking.plotting.revision.common import (
    GRAPH_LABELS,
    OCEAN_GRAPHS,
    OUTPUT_DIR,
    load_main,
    parse_args,
    present_dimacs_graphs,
    restrict_to_common_queries,
)

ALGORITHMS = ["blrsc", "spire", "spire_pref_embed"]

K_PANELS = [2, 5, 10, 20]
MIN_COUNT = 3  # minimum data points for a bar to be shown
BUCKET_INDEX = 3  # bucket_percentages 0.1 .. 0.7 (query_buckets.py) -> 40 % diameter

BAR_ALPHA = 0.9

FIG_HEIGHT_IN = 2.08


def _median_at_bucket(rows: pd.DataFrame, bucket: int) -> tuple[dict[str, float], int, int]:
    """Return ({algo: median_total_s}, n, n_samplings) at the given bucket.

    n is the smallest per-algorithm row count at that bucket.
    """
    subset = rows[rows["bucket_target"] == bucket]

    result = {}
    n = min(int((subset["algorithm"] == algo).sum()) for algo in ALGORITHMS)
    for algo in ALGORITHMS:
        sub = subset[subset["algorithm"] == algo]
        if len(sub) >= MIN_COUNT:
            agg = median_over_samples(sub, ["algorithm"], "total_s")
            if not agg.empty:
                result[algo] = agg["total_s"].iloc[0]
    return result, n, max(1, subset["sampling_id"].nunique())

EXCLUDED_GRAPHS = {"atlantic_4"}


def build_aggregated(df: pd.DataFrame, graphs: list[str], buckets: dict[str, int], k: int) -> dict:
    """Return {graph_key: ({algo: median_total_s}, n)} for the given k at buckets[graph_key]."""
    df = df[df["k"] == k]

    result: dict = {}
    for g in graphs:
        rows = df[df["graph_key"] == g]
        if rows.empty:
            continue
        bucket = buckets[g]
        vals, n, n_samplings = _median_at_bucket(rows, bucket)
        if vals:
            result[g] = (vals, n, n_samplings)
            print(f"  k={k:>2} {GRAPH_LABELS[g]:<10} bucket {bucket:>4}  n={n:>4}  "
                  f"buckets present: {sorted(rows['bucket_target'].unique())}")
    return result


def _plot_panel(ax, graphs: list[str], data: dict, k: int) -> dict:
    """Draw one k-panel's bars onto ax. Returns {algo: legend_patch}."""
    n_algos = len(ALGORITHMS)
    x = np.arange(len(graphs))
    bar_width = 0.8 / n_algos

    legend_patches: dict[str, Patch] = {}

    for i, algo in enumerate(ALGORITHMS):
        offset = (i - n_algos / 2 + 0.5) * bar_width
        face = mcolors.to_rgba(ALGO_COLORS[algo], alpha=BAR_ALPHA)
        hatch = ALGO_HATCHES[algo]

        xs = [x[j] + offset for j, g in enumerate(graphs) if algo in data.get(g, ({}, 0))[0]]
        ys = [data[g][0][algo] for g in graphs if algo in data.get(g, ({}, 0))[0]]

        if not xs:
            continue

        ax.bar(
            xs, ys, bar_width,
            color=face, edgecolor="#333333", linewidth=BAR_EDGE_LINEWIDTH,
            hatch=hatch,
        )
        legend_patches[algo] = Patch(
            facecolor=face, edgecolor="#333333", linewidth=BAR_EDGE_LINEWIDTH,
            hatch=hatch,
        )

    ax.set_yscale("log")
    ax.set_axisbelow(True)

    ax.set_xticks(x)
    ax.set_xticklabels([GRAPH_LABELS[g] for g in graphs], rotation=45, ha="right", rotation_mode="anchor")

    ax.text(
        0.05, 0.95, f"$k = {k}$",
        transform=ax.transAxes, ha="left", va="top",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
    )

    return legend_patches


def plot(graphs: list[str], data_by_k: dict[int, dict]) -> tuple[plt.Figure, list]:
    apply_base_style()

    n_panels = len(K_PANELS)
    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(FULL_WIDTH_IN, FIG_HEIGHT_IN),
        squeeze=False,
        sharey=True,
    )

    legend_patches: dict[str, Patch] = {}
    for col, k in enumerate(K_PANELS):
        patches = _plot_panel(axes[0][col], graphs, data_by_k.get(k, {}), k)
        for algo, patch in patches.items():
            legend_patches.setdefault(algo, patch)

    for col in range(1, n_panels):
        axes[0][col].tick_params(labelleft=False)

    for ax in axes.flat:
        configure_log_yticks(ax)

    fig.supylabel("total time (s)", fontsize=TICK_SIZE, x=0.04)

    legend_items = [
        (legend_patches[algo], ALGO_LABELS[algo])
        for algo in ALGORITHMS
        if algo in legend_patches
    ]
    fig.tight_layout(rect=[0.025, 0, 1, 1])
    return fig, legend_items


def main() -> None:
    args = parse_args(__doc__.splitlines()[0])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_main()
    df = df[df["algorithm"].isin(ALGORITHMS)]
    buckets = {g: sorted(rows["bucket_target"].unique())[BUCKET_INDEX]
               for g, rows in df.groupby("graph_key")}
    if not args.all_queries:
        df = restrict_to_common_queries(df, ALGORITHMS)
    graphs = present_dimacs_graphs(df) + [g for g in OCEAN_GRAPHS if g not in EXCLUDED_GRAPHS]

    data_by_k = {k: build_aggregated(df, graphs, buckets, k) for k in K_PANELS}
    if not any(data_by_k.values()):
        print("No data — skipping")
        return

    fig, legend_items = plot(graphs, data_by_k)
    out_path = OUTPUT_DIR / "overview_by_k.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    save_legend_figure(legend_items, OUTPUT_DIR / "legend_overview_by_k.pdf", orientation="vertical")


if __name__ == "__main__":
    main()
