"""Shared visual style for all figures."""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Algorithm display names, in legend and plotting order.
ALGO_LABELS: dict[str, str] = {
    "blrsc": "BLRSC",
    "spire": "SPIRE",
    "spire_pref_embed": "SPIRE-E",
    "spire_given_alpha": "SPIRE-I",
}

# Colorblind-safe palette (Wong 2011): the baseline in vermillion, the SPIRE
# variants in shades of blue.
ALGO_COLORS: dict[str, str] = {
    "blrsc": "#D55E00",        # vermillion
    "spire": "#0072B2",        # blue
    "spire_pref_embed": "#56B4E9",  # sky blue
    "spire_given_alpha": "#CC79A7",  # pink/purple
}

# Distinct markers per algorithm for grayscale printing.
ALGO_MARKERS: dict[str, str] = {
    "blrsc": "^",              # triangle-up
    "spire": "o",              # circle
    "spire_pref_embed": "s",   # square
    "spire_given_alpha": "D",  # diamond
}

# Hatch patterns per algorithm, so bar charts also work in grayscale.
ALGO_HATCHES: dict[str, str] = {
    "blrsc": "///",
    "spire": "",
    "spire_pref_embed": "xxx",
    "spire_given_alpha": "...",
}

# BLRSC and SPIRE visit the same nodes, so nodes_visited plots show them as
# one series.
NODES_COMBINED_LABEL = "BLRSC/SPIRE"
NODES_COMBINED_COLOR = "#000000"  # black, distinct from SPIRE-E's light blue in grayscale

# Figure dimensions (double-column layout)
FULL_WIDTH_IN = 7.0    # full text width
COL_WIDTH_IN = 3.33    # single column width

# Per-row panel height and fixed margins (inches) for the row/column matrix
# figures (plot_runtime_vs_hops_matrix.py, plot_nodes_visited_hops.py), so a
# row has the same height in every such figure regardless of its row count.
# The margins are taken from the tight_layout output of this layout.
MATRIX_ROW_HEIGHT_IN = 0.84
MATRIX_TOP_MARGIN_IN = 0.30
MATRIX_BOTTOM_MARGIN_IN = 0.49
MATRIX_ROW_GAP_IN = 0.34

# Typography
FONT_SIZE = 8
TICK_SIZE = 7
LEGEND_SIZE = 7
LINE_WIDTH = 1.2
MARKER_SIZE = 3
BAR_EDGE_LINEWIDTH = 0.6  # outline width for bars and their legend swatches


def set_xticks_pruned(ax, ticks: list) -> None:
    """Set explicit x-ticks, dropping ticks closer to their predecessor than
    60 % of the median tick gap. The first tick is always kept.
    """
    if not ticks:
        return
    s = sorted(ticks)
    gaps = [s[i + 1] - s[i] for i in range(len(s) - 1)]
    if not gaps:
        ax.set_xticks(s)
        return
    median_gap = sorted(gaps)[len(gaps) // 2]
    threshold = 0.6 * median_gap
    pruned = [s[0]]
    for t in s[1:]:
        if t - pruned[-1] >= threshold:
            pruned.append(t)
    ax.set_xticks(pruned)


def matrix_fig_height_in(n_rows: int) -> float:
    """Figure height for an n_rows matrix figure with MATRIX_ROW_HEIGHT_IN of
    axes height per row, including the fixed margins and row gaps."""
    return (
        MATRIX_TOP_MARGIN_IN + MATRIX_BOTTOM_MARGIN_IN
        + n_rows * MATRIX_ROW_HEIGHT_IN
        + (n_rows - 1) * MATRIX_ROW_GAP_IN
    )


def apply_matrix_row_margins(fig, fig_height_in: float) -> None:
    """Set top/bottom/hspace from the fixed MATRIX_* inch values.

    Call after fig.tight_layout(); left/right/wspace are left unchanged.
    """
    fig.subplots_adjust(
        top=1 - MATRIX_TOP_MARGIN_IN / fig_height_in,
        bottom=MATRIX_BOTTOM_MARGIN_IN / fig_height_in,
        hspace=MATRIX_ROW_GAP_IN / MATRIX_ROW_HEIGHT_IN,
    )


def configure_log_yticks(ax) -> None:
    """One labeled major tick per decade, unlabeled minor ticks at 2-9."""
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=[1.0], numticks=100))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=range(2, 10), numticks=100))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def save_legend_figure(items: list, out_path, orientation: str = "horizontal", ncol: int | None = None) -> None:
    """Save a standalone legend figure from [(handle, label), ...] pairs.

    orientation="vertical" gives a narrow legend to place beside a plot;
    `ncol` sets the number of columns.
    """
    if not items:
        return
    apply_base_style()
    if orientation == "vertical":
        ncol = ncol or 1
        nrow = -(-len(items) // ncol)  # ceil division
        fig = plt.figure(figsize=(1.6 * ncol, 0.28 * nrow + 0.15))
    else:
        ncol = ncol or len(items)
        fig = plt.figure(figsize=(FULL_WIDTH_IN, 0.5))
    fig.legend(
        [h for h, _ in items],
        [l for _, l in items],
        loc="center",
        ncol=ncol,
        frameon=True,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved legend {out_path}")


def apply_base_style() -> None:
    """Apply rcParams that should be consistent across all figures."""
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "lines.linewidth": LINE_WIDTH,
        "lines.markersize": MARKER_SIZE,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "pdf.fonttype": 42,   # embed fonts as Type 1 / TrueType (LaTeX-compatible)
        "ps.fonttype": 42,
    })
