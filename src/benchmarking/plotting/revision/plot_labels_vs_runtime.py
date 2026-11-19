"""Total runtime vs. number of generated labels.

Log-log scatter with one marker per algorithm (BLRSC, SPIRE, SPIRE-E), pooled
over all k and graphs (Atlantic 5 and the DIMACS road networks). Each point is
one (algorithm, graph, k, hop bucket) group, aggregated with
median_over_samples. By default only queries completed by all three
algorithms are used.

Input:  ocean_r3, dimacs_r3
Usage:  python src/benchmarking/plotting/revision/plot_labels_vs_runtime.py [--all-queries]
Output: data/plots/revision/labels_vs_runtime.pdf, legend_labels_vs_runtime.pdf
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.loader import median_over_samples
from benchmarking.plotting.style import (
    ALGO_COLORS,
    ALGO_LABELS,
    ALGO_MARKERS,
    COL_WIDTH_IN,
    apply_base_style,
    save_legend_figure,
)
from benchmarking.plotting.revision.common import (
    DIMACS_GRAPHS,
    OCEAN_GRAPHS,
    OUTPUT_DIR,
    load_main,
    parse_args,
    restrict_to_common_queries,
)

ALGORITHMS = ["blrsc", "spire", "spire_pref_embed"]

GRAPHS = [g for g in OCEAN_GRAPHS if g != "atlantic_4"] + DIMACS_GRAPHS

MARKER_SIZE = 14
POINT_ALPHA = 0.7

FIG_SIZE_IN = (COL_WIDTH_IN * 0.85, COL_WIDTH_IN * 0.55)


def build_scatter_data(all_queries: bool) -> dict[str, pd.DataFrame]:
    """Return {algo: DataFrame(x=generated_labels, y=total_s)}, one row per
    (graph, k, hop-bucket) group."""
    df = load_main()
    df = df[df["algorithm"].isin(ALGORITHMS) & df["graph_key"].isin(GRAPHS)]
    if not all_queries:
        df = restrict_to_common_queries(df, ALGORITHMS)

    result = {}
    for algo, group in df.groupby("algorithm"):
        agg = median_over_samples(
            group, ["graph_key", "k", "bucket_target"], ["generated_labels", "total_s"],
        )
        result[algo] = agg.rename(columns={"generated_labels": "x", "total_s": "y"})
        print(f"  {algo:<17} {len(group):>5} queries -> {len(agg):>3} points")
    return result


SCATTER_SHUFFLE_SEED = 0


def plot(data: dict[str, pd.DataFrame]) -> tuple[plt.Figure, list]:
    apply_base_style()

    fig, ax = plt.subplots(figsize=FIG_SIZE_IN)

    legend_items = []
    for algo in ALGORITHMS:
        if algo not in data or data[algo].empty:
            continue
        legend_items.append((
            plt.Line2D([0], [0], marker=ALGO_MARKERS[algo], linestyle="",
                       color=ALGO_COLORS[algo], markersize=5),
            ALGO_LABELS[algo],
        ))

    # Random draw order so that no algorithm is always drawn on top.
    pooled = pd.concat(
        [data[algo].assign(algo=algo) for algo in ALGORITHMS if algo in data and not data[algo].empty],
        ignore_index=True,
    )
    pooled = pooled.sample(frac=1.0, random_state=SCATTER_SHUFFLE_SEED)

    for row in pooled.itertuples():
        ax.scatter(
            row.x, row.y,
            s=MARKER_SIZE, marker=ALGO_MARKERS[row.algo],
            color=ALGO_COLORS[row.algo], alpha=POINT_ALPHA,
            linewidths=0,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_axisbelow(True)

    ax.set_xlabel("paths generated")
    ax.set_ylabel("total time (s)")

    fig.tight_layout()
    return fig, legend_items


def main() -> None:
    args = parse_args(__doc__.splitlines()[0])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = build_scatter_data(args.all_queries)
    if not any(not df.empty for df in data.values()):
        print("No data — skipping")
        return

    fig, legend_items = plot(data)
    out_path = OUTPUT_DIR / "labels_vs_runtime.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    save_legend_figure(legend_items, OUTPUT_DIR / "legend_labels_vs_runtime.pdf", orientation="vertical")


if __name__ == "__main__":
    main()
