"""Total runtime vs. actual hop distance, one panel per graph and k.

Rows are graphs (DIMACS road networks, then Atlantic; EXCLUDED_GRAPHS left
out), columns k = 2, 5, 10, 20; one line per algorithm, log y axis shared per
row. BLRSC uses all available queries, SPIRE and SPIRE-E only the queries both
completed; hollow markers show bucket medians over fewer than all queries. The smallest hop bucket of each graph is omitted. A second figure
(_subset) contains only the rows in SUBSET_GRAPHS.

Input:  ocean_r3, dimacs_r3
Usage:  python src/benchmarking/plotting/revision/plot_runtime_vs_hops_matrix.py
Output: data/plots/revision/runtime_vs_hops_matrix.pdf, runtime_vs_hops_matrix_subset.pdf,
        legend_runtime_vs_hops_matrix.pdf
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.loader import median_over_samples
from benchmarking.plotting.style import (
    ALGO_COLORS,
    ALGO_LABELS,
    ALGO_MARKERS,
    COL_WIDTH_IN,
    TICK_SIZE,
    apply_base_style,
    apply_matrix_row_margins,
    configure_log_yticks,
    matrix_fig_height_in,
    save_legend_figure,
)
from benchmarking.plotting.revision.common import (
    QUERIES_PER_BUCKET,
    COUNT_FONT_SIZE,
    GRAPH_LABELS,
    N_BUCKETS,
    count_label,
    OCEAN_GRAPHS,
    OUTPUT_DIR,
    load_main,
    present_dimacs_graphs,
    restrict_to_common_queries,
)

ALGORITHMS = ["blrsc", "spire", "spire_pref_embed"]  # legend order
DRAW_ORDER = ["spire_pref_embed", "spire", "blrsc"]  # later lines are drawn on top
COMMON_QUERY_ALGORITHMS = ["spire", "spire_pref_embed"]  # restricted to their common queries
METRIC = "total_s"

K_PANELS = [2, 5, 10, 20]  # column order

MIN_BUCKET_SIZE = 5

# rows of the _subset figure, in the full figure's row order
SUBSET_GRAPHS = ["dimacs_ny", "dimacs_bay", "dimacs_nw", "atlantic_4", "atlantic_5"]

SHOW_COUNT_LABEL = False
EXCLUDED_GRAPHS = {"atlantic_4", "dimacs_col", "dimacs_fla", "dimacs_ne"}

# (graph, k, k_ref): the last bucket of (graph, k) is evaluated on the same
# query pairs as that of (graph, k_ref), so the two panels are comparable.
SAME_LAST_BUCKET_QUERIES = [("dimacs_nw", 10, 20)]


def build_panel_series(df: pd.DataFrame, graph_key: str, k: int, metric: str,
                       algorithms: list[str] = ALGORITHMS) -> tuple[dict, int, int]:
    """Return ({algo: DataFrame(x, y)}, n, n_samplings) for one (graph, k)
    panel, where n is the smallest per-algorithm query count in the panel."""
    df = df[(df["graph_key"] == graph_key) & (df["k"] == k)]

    series: dict = {}
    for algo, group in df.groupby("algorithm"):
        counts = group.groupby("bucket_target")[metric].count().rename("n")
        x_vals = group.groupby("bucket_target")["actual_hops"].median().rename("x")
        y_vals = median_over_samples(group, ["bucket_target"], metric).set_index("bucket_target")[metric].rename("y")
        agg = x_vals.to_frame().join([y_vals, counts]).reset_index(drop=True)
        agg = agg[agg["n"] >= MIN_BUCKET_SIZE].sort_values("x")
        if not agg.empty:
            series[algo] = agg
    n = int(df.groupby("algorithm").size().reindex(algorithms, fill_value=0).min())
    return series, n, max(1, df["sampling_id"].nunique())


def plot(graph_rows: list[str], data: dict) -> tuple[plt.Figure, list]:
    apply_base_style()

    n_rows = len(graph_rows)
    n_cols = len(K_PANELS)
    fig_height_in = matrix_fig_height_in(n_rows)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(COL_WIDTH_IN * 1.1, fig_height_in),
        squeeze=False,
        sharey="row",
    )

    legend_handles: dict[str, object] = {}

    for row, graph_key in enumerate(graph_rows):
        for col, k in enumerate(K_PANELS):
            ax = axes[row][col]
            series, n, n_samplings = data.get((graph_key, k), ({}, 0, 1))

            for algo in DRAW_ORDER:
                if algo not in series:
                    continue
                agg = series[algo]
                (line,) = ax.plot(
                    agg["x"], agg["y"],
                    color=ALGO_COLORS[algo], linestyle="solid",
                    marker=ALGO_MARKERS[algo], clip_on=False,
                )
                # hollow markers: the bucket median rests on fewer than all queries
                part = agg[agg["n"] < QUERIES_PER_BUCKET * n_samplings]
                if not part.empty:
                    ax.plot(part["x"], part["y"], linestyle="none", marker=ALGO_MARKERS[algo],
                            markerfacecolor="white", markeredgecolor=ALGO_COLORS[algo],
                            clip_on=False, zorder=line.get_zorder() + 0.1)
                    print(f"    hollow: {graph_key} k={k} {algo} n={part['n'].tolist()}")
                if algo not in legend_handles:
                    legend_handles[algo] = line

            label = count_label(n, N_BUCKETS - 1, n_samplings)  # smallest bucket left out
            if label and SHOW_COUNT_LABEL:
                ax.text(0.97, 0.03, label, transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=COUNT_FONT_SIZE)

            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=2, integer=True, prune=None))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: str(int(v))))
            ax.set_yscale("log")

            if row == 0:
                ax.set_title(f"$k = {k}$")
            if row == n_rows - 1:
                ax.set_xlabel("# hops")
            if col == 0:
                ax.set_ylabel(GRAPH_LABELS[graph_key])

    for row in range(n_rows):
        for col in range(1, n_cols):
            axes[row][col].tick_params(labelleft=False)

    for ax in axes.flat:
        configure_log_yticks(ax)

    legend_items = [
        (legend_handles[algo], ALGO_LABELS[algo])
        for algo in ALGORITHMS
        if algo in legend_handles
    ]

    fig.tight_layout(rect=[0.01, 0, 1, 1])
    apply_matrix_row_margins(fig, fig_height_in)
    fig.supylabel("total time (s)", fontsize=TICK_SIZE, x=0.01)
    return fig, legend_items


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_main()
    df = df[df["algorithm"].isin(ALGORITHMS)]
    # drop each graph's smallest hop bucket
    df = df[df["bucket_target"] != df.groupby("graph_key")["bucket_target"].transform("min")]
    df = pd.concat([
        df[~df["algorithm"].isin(COMMON_QUERY_ALGORITHMS)],
        restrict_to_common_queries(df, COMMON_QUERY_ALGORITHMS),
    ])
    pair_keys = ["sampling_id", "source", "target"]
    for graph_key, k, k_ref in SAME_LAST_BUCKET_QUERIES:
        last = df.loc[df["graph_key"] == graph_key, "bucket_target"].max()
        in_bucket = (df["graph_key"] == graph_key) & (df["bucket_target"] == last)
        ref = df[in_bucket & (df["k"] == k_ref) & df["algorithm"].isin(COMMON_QUERY_ALGORITHMS)]
        ref_pairs = pd.MultiIndex.from_frame(ref[pair_keys].drop_duplicates())
        target = in_bucket & (df["k"] == k) & df["algorithm"].isin(COMMON_QUERY_ALGORITHMS)
        keep = pd.MultiIndex.from_frame(df[pair_keys]).isin(ref_pairs)
        df = df[~target | keep]
    graph_rows = [g for g in present_dimacs_graphs(df) + OCEAN_GRAPHS if g not in EXCLUDED_GRAPHS]

    data = {
        (graph_key, k): build_panel_series(df, graph_key, k, METRIC)
        for graph_key in graph_rows
        for k in K_PANELS
    }
    for (graph_key, k), (_, n, _) in data.items():
        print(f"  {GRAPH_LABELS[graph_key]:<10} k={k:>2}  n={n}")
    if not any(series for series, _, _ in data.values()):
        print("No data — skipping")
        return

    subset_rows = [g for g in graph_rows if g in SUBSET_GRAPHS]
    for rows, name in [(graph_rows, "runtime_vs_hops_matrix"), (subset_rows, "runtime_vs_hops_matrix_subset")]:
        fig, legend_items = plot(rows, data)
        out_path = OUTPUT_DIR / f"{name}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    save_legend_figure(legend_items, OUTPUT_DIR / "legend_runtime_vs_hops_matrix.pdf")


if __name__ == "__main__":
    main()
