"""Embedding build share and SPIRE-E / SPIRE total-time ratio per k.

Three panels: embedding build time / total time for SPIRE and for SPIRE-E,
and the total time (query + embedding) of SPIRE-E over SPIRE. One line per
graph (Atlantic 5 and SUBSET_DIMACS_GRAPHS). Same queries as plot_overview_by_k.py:
the 40 % hop bucket, restricted to the queries BLRSC, SPIRE and SPIRE-E all
completed; points with fewer than MIN_QUERIES queries are dropped.

Input:  ocean_r3, dimacs_r3
Usage:  python src/benchmarking/plotting/revision/plot_runtime_breakdown_ratios.py
Output: data/plots/revision/runtime_breakdown_ratios.pdf, legend_runtime_breakdown_ratios.pdf
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.loader import median_over_samples
from benchmarking.plotting.style import (
    COL_WIDTH_IN,
    TICK_SIZE,
    apply_base_style,
    save_legend_figure,
    set_xticks_pruned,
)
from benchmarking.plotting.revision.common import (
    DIMACS_GRAPHS,
    GRAPH_COLORS,
    GRAPH_LABELS,
    GRAPH_MARKERS,
    OCEAN_GRAPHS,
    OUTPUT_DIR,
    load_main,
    restrict_to_common_queries,
)
import benchmarking.plotting.revision.plot_overview_by_k as overview

K_VALUES = [2, 5, 10, 20]

ALGORITHMS = ["spire", "spire_pref_embed"]

# dashed lines for the graphs whose markers overlap others
GRAPH_LINESTYLES = {"atlantic_5": (0, (3, 1.5)), "dimacs_fla": (0, (3, 1.5))}

# Representative DIMACS subset (small / medium / large, and high / middle / low
# SPIRE-E embedding share); BAY behaves like NY, NW and NE like COL.
SUBSET_DIMACS_GRAPHS = ["dimacs_ny", "dimacs_col", "dimacs_fla"]

GRAPHS = [g for g in OCEAN_GRAPHS if g != "atlantic_4"] + [
    g for g in DIMACS_GRAPHS if g in SUBSET_DIMACS_GRAPHS
]

MIN_QUERIES = 5  # per (graph, k) point, per algorithm

PANEL_CONFIG = [
    ("embed_ratio_spire", "embedding / total\n(SPIRE)"),
    ("embed_ratio_spire_pref_embed", "embedding / total\n(SPIRE-E)"),
    ("total_ratio", "SPIRE-E / SPIRE\ntotal time"),
]

FIG_HEIGHT_IN = 1.5


def build_ratios(df: pd.DataFrame, graph_key: str) -> pd.DataFrame | None:
    """Return DataFrame(k, total_ratio, embed_ratio_spire,
    embed_ratio_spire_pref_embed) for one graph, or None if no data."""
    df = df[(df["graph_key"] == graph_key) & df["k"].isin(K_VALUES)].copy()
    df["query_s"] = df["runtime_ms"] / 1000.0
    df["embed_s"] = df["embedding_build_ms"].fillna(0) / 1000.0

    counts = df[df["algorithm"] == "spire"].groupby("k").size()
    per_algo = {}
    for algo, group in df.groupby("algorithm"):
        agg = median_over_samples(group, ["k"], ["query_s", "embed_s"]).sort_values("k")
        if not agg.empty:
            per_algo[algo] = agg.set_index("k")

    if "spire" not in per_algo or "spire_pref_embed" not in per_algo:
        return None

    base = per_algo["spire"]
    embed = per_algo["spire_pref_embed"]

    rows = []
    for k in sorted(set(base.index) & set(embed.index)):
        if counts.get(k, 0) < MIN_QUERIES:
            continue
        total_base = float(base.loc[k, "query_s"])  # runtime_ms includes the embedding build
        total_embed = float(embed.loc[k, "query_s"])
        if total_base <= 0 or total_embed <= 0:
            continue
        rows.append({
            "k": k,
            "n": int(counts[k]),
            "total_ratio": total_embed / total_base,
            "embed_ratio_spire": float(base.loc[k, "embed_s"]) / total_base,
            "embed_ratio_spire_pref_embed": float(embed.loc[k, "embed_s"]) / total_embed,
        })

    return pd.DataFrame(rows) if rows else None


def plot(data: dict) -> tuple[plt.Figure, list]:
    apply_base_style()

    fig, axes = plt.subplots(
        1, len(PANEL_CONFIG), figsize=(COL_WIDTH_IN * 1.15, FIG_HEIGHT_IN),
        constrained_layout=True,
    )
    axes[1].sharey(axes[0])  # the two embedding/total ratios share a scale

    legend_handles: dict = {}

    for col, (ratio_col, title) in enumerate(PANEL_CONFIG):
        ax = axes[col]
        for graph_key in GRAPHS:
            ratios = data.get(graph_key)
            if ratios is None or ratios.empty:
                continue
            (line,) = ax.plot(
                ratios["k"], ratios[ratio_col],
                color=GRAPH_COLORS[graph_key], marker=GRAPH_MARKERS[graph_key],
                linestyle=GRAPH_LINESTYLES.get(graph_key, "solid"), clip_on=False,
            )
            if graph_key not in legend_handles:
                legend_handles[graph_key] = line

        if ratio_col == "total_ratio":
            # break-even: below 1, SPIRE-E is faster than SPIRE
            ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="--", alpha=0.7, zorder=0)
        # no 2.5 steps, so ticks stay at 1-2 decimals (0.02 rather than 0.025)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4 if col < 2 else 5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        set_xticks_pruned(ax, K_VALUES)
        ax.set_title(title, fontsize=TICK_SIZE)
        ax.set_xlabel("$k$")
        if col == 0:
            ax.set_ylabel("ratio")

    legend_items = [
        (legend_handles[g], GRAPH_LABELS[g])
        for g in GRAPHS
        if g in legend_handles
    ]
    return fig, legend_items


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # same queries as plot_overview_by_k: the 40 % hop bucket, restricted
    # to the queries BLRSC, SPIRE and SPIRE-E all completed
    df = load_main()
    df = df[df["algorithm"].isin(overview.ALGORITHMS)]
    buckets = {g: sorted(rows["bucket_target"].unique())[overview.BUCKET_INDEX]
               for g, rows in df.groupby("graph_key")}
    df = restrict_to_common_queries(df, overview.ALGORITHMS)
    df = df[df["bucket_target"] == df["graph_key"].map(buckets)]
    df = df[df["algorithm"].isin(ALGORITHMS)]
    data = {graph_key: build_ratios(df, graph_key) for graph_key in GRAPHS}
    for graph_key, ratios in data.items():
        if ratios is not None:
            print(f"  {GRAPH_LABELS[graph_key]:<10} " + "  ".join(
                f"k={int(r.k)}: n={int(r.n)}" for r in ratios.itertuples()))
    if not any(v is not None for v in data.values()):
        print("No data — skipping")
        return

    fig, legend_items = plot(data)
    out_path = OUTPUT_DIR / "runtime_breakdown_ratios.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")

    save_legend_figure(legend_items, OUTPUT_DIR / "legend_runtime_breakdown_ratios.pdf")


if __name__ == "__main__":
    main()
