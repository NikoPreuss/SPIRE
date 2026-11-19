"""Benchmark configuration: Atlantic ocean and DIMACS road graphs, k values,
algorithms, experiment ids (result folder names) and the SPIRE-I alpha
intervals.
"""
from __future__ import annotations

import numpy as np

from benchmarking.experiment import SAMPLING_IDS, SAMPLING_SEEDS, OCEAN_MIN_SPEED, OCEAN_MAX_SPEED
from objectives.preference import AlphaInterval, alpha_border

OCEAN_GRAPH_FAMILY = "atlantic"
OCEAN_RESOLUTIONS = [3, 4, 5]

# DIMACS instance code (src.domains.street.dimacs.DIMACS_INSTANCES) -> graph family name.
DIMACS_FAMILIES: dict[str, str] = {
    "BAY": "dimacs_bay",
    "COL": "dimacs_col",
    "NY": "dimacs_ny",
    "FLA": "dimacs_fla",
    "NW": "dimacs_nw",
    "NE": "dimacs_ne",
}

K_VALUES = [2, 5, 10, 20]

ALGORITHMS = ["blrsc", "spire", "spire_pref_embed"]
ALPHA_ALGORITHM = "spire_given_alpha"

# Experiment ids, used as result folder names.
OCEAN_EXPERIMENT_ID = "ocean_r3"
DIMACS_EXPERIMENT_ID = "dimacs_r3"
# SPIRE-I runs (ocean and DIMACS share one folder; rows are told apart by
# graph_family). Interval: Q50 +- a fraction of the IQR of the edge alpha
# borders (derive_alpha_interval). On Atlantic at k = 5 the narrowest interval
# falls into a gap between two border bands (0.35 % of the borders, not ~12 %).
ALPHA_EXPERIMENT_ID = "alpha_r3"
DIMACS_ALPHA_EXPERIMENT_ID = "alpha_r3"

# SPIRE-I interval widths (see derive_alpha_interval) -> (full width as a fraction
# of the IQR of the alpha borders, experiment id of its runs). Parameter files:
# jobscripts/generate_params.py (default width), generate_params_alpha_widths.py.
ALPHA_WIDTHS: dict[str, tuple[float, str]] = {
    "iqr4": (0.25, ALPHA_EXPERIMENT_ID),  # [Q50 - IQR/8, Q50 + IQR/8], ~12 % of the borders
    "iqr2": (0.5, "alpha_r3_iqr2"),       # [Q50 - IQR/4, Q50 + IQR/4], ~25 %
    "iqr": (1.0, "alpha_r3_iqr"),         # [Q50 - IQR/2, Q50 + IQR/2], ~50 %
}
DEFAULT_ALPHA_WIDTH = "iqr4"

# k values for SPIRE-I. At k = 2 the DIMACS borders have IQR = 0, so every
# width gives the same single-point interval.
ALPHA_K_VALUES = K_VALUES

# Parameters of alpha_interval_from_borders (shares of all borders).
BORDER_GROUP_DECIMALS = 12  # borders equal after rounding form one group
QUANTILE_TOLERANCE = 0.005
NARROW_TOLERANCE = 0.05
COVERAGE_TOLERANCE = 0.001


def derive_alpha_interval(graph, iqr_fraction: float = 0.25) -> AlphaInterval:
    """Alpha interval sized from the graph's alpha-border distribution.

    Width = iqr_fraction * IQR of the alpha borders between consecutive edge
    cost vectors, centred on their median and clipped to [0, 1]. Returns
    [0, 1] if k < 2 or no borders exist, a single point if the IQR is 0.
    """
    if graph.k < 2:
        return AlphaInterval(0.0, 1.0)

    borders = edge_alpha_borders(graph)
    if borders.size == 0:
        return AlphaInterval(0.0, 1.0)

    q25 = float(np.percentile(borders, 25))
    q50 = float(np.percentile(borders, 50))
    q75 = float(np.percentile(borders, 75))
    half_width = (q75 - q25) * iqr_fraction / 2.0

    return AlphaInterval(max(0.0, q50 - half_width), min(1.0, q50 + half_width))


def alpha_interval_from_borders(borders: np.ndarray, coverage: float) -> AlphaInterval:
    """Alpha interval around the median border covering about the share
    `coverage` of the borders."""
    lower, upper = np.percentile(borders, [50 - 50 * coverage, 50 + 50 * coverage])
    if abs(np.mean((borders >= lower) & (borders <= upper)) - coverage) <= QUANTILE_TOLERANCE:
        return AlphaInterval(max(0.0, float(lower)), min(1.0, float(upper)))

    values, counts = np.unique(np.round(borders, BORDER_GROUP_DECIMALS), return_counts=True)
    n, target = borders.size, coverage * borders.size

    # cum[i]: borders in groups 0 .. i-1, so groups lo .. hi hold cum[hi + 1] - cum[lo]
    cum = np.concatenate(([0], np.cumsum(counts)))
    median_group = int(np.searchsorted(cum[1:], n / 2))  # first group reaching the median
    # interval ends of a run starting at group lo / ending at group hi
    lowers = np.concatenate(([borders.min()], (values[:-1] + values[1:]) / 2))
    uppers = np.concatenate(((values[:-1] + values[1:]) / 2, [borders.max()]))

    # runs lo .. hi with lo <= median_group <= hi
    lo = np.arange(median_group + 1)

    # narrowest run within NARROW_TOLERANCE of the target share
    end = np.maximum(np.searchsorted(cum, cum[lo] + target - NARROW_TOLERANCE * n), median_group + 1)
    ok = end <= len(values)
    lo_ok, end_ok = lo[ok], end[ok]
    ok = np.abs(cum[end_ok] - cum[lo_ok] - target) <= NARROW_TOLERANCE * n
    if ok.any():
        lo_ok, end_ok = lo_ok[ok], end_ok[ok]
        best = int(np.argmin(uppers[end_ok - 1] - lowers[lo_ok]))
        lo_best, hi_best = int(lo_ok[best]), int(end_ok[best]) - 1
    else:
        # else the run closest to the target share (most central on ties)
        j = np.searchsorted(cum, cum[lo] + target)
        ends = np.clip(np.stack([j - 1, j]), median_group + 1, len(values))  # = hi + 1
        starts = np.broadcast_to(lo, ends.shape)
        error = np.floor(np.abs(cum[ends] - cum[starts] - target) / (COVERAGE_TOLERANCE * n))
        off_centre = np.abs(cum[ends] + cum[starts] - n)
        best = np.lexsort((off_centre.ravel(), error.ravel()))[0]
        lo_best, hi_best = int(starts.ravel()[best]), int(ends.ravel()[best]) - 1

    return AlphaInterval(max(0.0, float(lowers[lo_best])), min(1.0, float(uppers[hi_best])))


def edge_alpha_borders(graph) -> np.ndarray:
    """The alpha borders between consecutive cost vectors of every edge,
    as a float64 array (preallocated to limit peak memory)."""
    n_borders = 0
    max_borders = sum(len(adj) for adj in graph.adjacency) * (graph.k - 1)
    borders = np.empty(max_borders, dtype=np.float64)
    for adj in graph.adjacency:
        for _, costs in adj:
            for i in range(len(costs) - 1):
                try:
                    borders[n_borders] = alpha_border(costs[i], costs[i + 1])
                    n_borders += 1
                except ValueError:
                    pass
    return borders[:n_borders]
