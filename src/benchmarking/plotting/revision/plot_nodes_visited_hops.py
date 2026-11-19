"""Nodes visited vs. actual hop distance on Atlantic 5 and DIMACS NY.

Rows are the two graphs, columns k = 2, 5, 10, 20; log y axis. SPIRE is not
drawn separately: the BLRSC line (grey, "BLRSC/SPIRE") stands for both. By
default only queries completed by both BLRSC and SPIRE-E are used. The
smallest hop bucket of each graph is omitted, as in
plot_runtime_vs_hops_matrix.py.

Input:  ocean_r3, dimacs_r3
Usage:  python src/benchmarking/plotting/revision/plot_nodes_visited_hops.py [--all-queries]
Output: data/plots/revision/nodes_visited_hops.pdf,
        legend_nodes_visited_hops.pdf
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.style import (
    ALGO_COLORS,
    ALGO_LABELS,
    ALGO_MARKERS,
    COL_WIDTH_IN,
    NODES_COMBINED_COLOR,
    NODES_COMBINED_LABEL,
    TICK_SIZE,
    apply_base_style,
    apply_matrix_row_margins,
    configure_log_yticks,
    matrix_fig_height_in,
    save_legend_figure,
)
from benchmarking.plotting.revision.common import (
    COUNT_FONT_SIZE,
    N_BUCKETS,
    count_label,
    GRAPH_LABELS,
    OUTPUT_DIR,
    load_main,
    parse_args,
    restrict_to_common_queries,
)
from benchmarking.plotting.revision.plot_runtime_vs_hops_matrix import build_panel_series

ALGORITHMS = ["blrsc", "spire_pref_embed"]  # blrsc also represents spire
METRIC = "nodes_visited"

STREET_GRAPH = "dimacs_ny"

GRAPH_ROWS = ["atlantic_5", STREET_GRAPH]

K_PANELS = [2, 5, 10, 20]

FIG_HEIGHT_IN = matrix_fig_height_in(len(GRAPH_ROWS))


def plot(data: dict) -> tuple[plt.Figure, list]:
    apply_base_style()

    n_rows = len(GRAPH_ROWS)
    n_cols = len(K_PANELS)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(COL_WIDTH_IN * 1.1, FIG_HEIGHT_IN),
        squeeze=False,
        sharey="row",
    )

    legend_handles: dict[str, object] = {}

    for row, graph_key in enumerate(GRAPH_ROWS):
        for col, k in enumerate(K_PANELS):
            ax = axes[row][col]
            series, n, n_samplings = data.get((graph_key, k), ({}, 0, 1))

            for algo in ALGORITHMS:
                if algo not in series:
                    continue
                agg = series[algo]
                is_combined = algo == "blrsc"
                color = NODES_COMBINED_COLOR if is_combined else ALGO_COLORS[algo]
                (line,) = ax.plot(
                    agg["x"], agg["y"],
                    color=color, linestyle="solid",
                    marker=ALGO_MARKERS[algo], clip_on=False,
                )
                handle_key = "combined" if is_combined else algo
                if handle_key not in legend_handles:
                    legend_handles[handle_key] = line

            label = count_label(n, N_BUCKETS - 1, n_samplings)  # smallest bucket left out
            if label:
                ax.text(0.97, 0.03, label, transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=COUNT_FONT_SIZE)

            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=3, integer=True, prune=None))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: str(int(v))))
            ax.set_yscale("log")
            ax.set_axisbelow(True)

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

    legend_items = []
    if "combined" in legend_handles:
        legend_items.append((legend_handles["combined"], NODES_COMBINED_LABEL))
    if "spire_pref_embed" in legend_handles:
        legend_items.append((legend_handles["spire_pref_embed"], ALGO_LABELS["spire_pref_embed"]))

    fig.tight_layout(rect=[0.01, 0, 1, 1])
    apply_matrix_row_margins(fig, FIG_HEIGHT_IN)
    fig.supylabel("nodes visited", fontsize=TICK_SIZE, x=0.01)
    return fig, legend_items


def main() -> None:
    args = parse_args(__doc__.splitlines()[0])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_main()
    df = df[df["algorithm"].isin(ALGORITHMS)]
    # drop each graph's smallest hop bucket
    df = df[df["bucket_target"] != df.groupby("graph_key")["bucket_target"].transform("min")]
    if not args.all_queries:
        df = restrict_to_common_queries(df, ALGORITHMS)

    data = {
        (graph_key, k): build_panel_series(df, graph_key, k, METRIC, ALGORITHMS)
        for graph_key in GRAPH_ROWS
        for k in K_PANELS
    }
    for (graph_key, k), (_, n, _) in data.items():
        print(f"  {GRAPH_LABELS[graph_key]:<10} k={k:>2}  n={n}")
    if not any(series for series, _, _ in data.values()):
        print("No data — skipping")
        return

    fig, legend_items = plot(data)
    out_path = OUTPUT_DIR / "nodes_visited_hops.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    save_legend_figure(legend_items, OUTPUT_DIR / "legend_nodes_visited_hops.pdf")


if __name__ == "__main__":
    main()
