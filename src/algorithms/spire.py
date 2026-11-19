from bisect import bisect_left
from collections import defaultdict

import numpy as np

from src.data_structures.pathLabel import PathLabel
from src.algorithms.base import ExpandContext, SearchStats, _run_search
from src.objectives.dominance import cost_is_linearly_dominated
from src.objectives.preference import AlphaInterval, EdgesPrefsFromNode, SkyPrefsAtNode, ensure_edge_prefs, alpha_ranges as _compute_alpha_ranges
from src.data_structures.graph import CostVector
from src.algorithms.blrsc import blrsc


def _pareto_filter_lb_vectors(
        lb_vectors: np.ndarray,
) -> tuple[np.ndarray, tuple[AlphaInterval, ...]]:
    """Reduce k x 2 lower-bound vectors to their lower-left convex hull.

    Returns the hull as an [m, 2] array sorted energy-efficient first (the
    order alpha_ranges expects) and one AlphaInterval per hull entry.
    """
    hull: list[tuple[float, float]] = []

    for vec in lb_vectors:
        v = (float(vec[0]), float(vec[1]))

        if not hull:
            hull.append(v)
            continue

        idx = bisect_left(hull, v[1], key=lambda x: x[1])

        if idx == 0:
            on_hull = v[1] < hull[0][1] or v[0] < hull[0][0]
        elif idx == len(hull):
            on_hull = v[0] < hull[-1][0]
        else:
            lx, ly = hull[idx - 1]
            rx, ry = hull[idx]
            on_hull = (rx - lx) * (v[1] - ly) - (ry - ly) * (v[0] - lx) > 0.0

        if on_hull:
            hull.insert(idx, v)

    if not hull:
        hull = [(0.0, 0.0)]

    hull_arr = np.array(hull, dtype=float)
    intervals = _compute_alpha_ranges(tuple(map(tuple, hull_arr)))
    return hull_arr, intervals


def _lb_for_path_pref(
        hull: np.ndarray,
        lowers: np.ndarray,
        uppers: np.ndarray,
        path_lowers: np.ndarray,
        path_uppers: np.ndarray,
) -> np.ndarray:
    """Lower-bound vectors for all active paths at a node, one row per path.

    For the preference interval [path_lowers[i], path_uppers[i]], dim 0 (time)
    takes the hull entry one step more time-efficient than the last
    intersecting hull interval, and dim 1 (energy) the entry one step more
    energy-efficient than the first one, clamped at the hull ends. Paths whose
    interval intersects no hull interval get hull.min(axis=0).

    The hull intervals partition [0, 1] in sorted order, so the intersecting
    range is found with two searchsorted calls.
    """
    m = len(hull)
    first_j = np.searchsorted(uppers, path_lowers, side="left")
    last_j = np.searchsorted(lowers, path_uppers, side="right") - 1

    no_overlap = first_j > last_j

    time_j = np.minimum(last_j + 1, m - 1)
    energy_j = np.maximum(first_j - 1, 0)

    lb = np.empty((len(path_lowers), 2))
    lb[:, 0] = hull[time_j, 0]
    lb[:, 1] = hull[energy_j, 1]

    if no_overlap.any():
        lb[no_overlap] = hull.min(axis=0)

    return lb


def forward_estimation_pruning_pref(
        pref_est_cache: dict,
        raw_lb_fn,
        current_node: int,
        target: int,
        path_skyline_at_node: list,
        sky_prefs_at_node: list,
        stats: SearchStats,
) -> None:
    """Preference-aware forward estimation pruning.

    For each active path at current_node, picks the lower-bound vector that
    matches the path's preference interval and prunes the path if
    path.cost + lb is linearly dominated by the target skyline.
    """
    paths = path_skyline_at_node[current_node]
    sky_prefs = sky_prefs_at_node[current_node]

    if not paths or not sky_prefs:
        return

    if current_node not in pref_est_cache:
        raw_lb = raw_lb_fn(current_node)
        hull, intervals = _pareto_filter_lb_vectors(raw_lb)
        lowers = np.array([iv.lower for iv in intervals])
        uppers = np.array([iv.upper for iv in intervals])
        pref_est_cache[current_node] = (hull, lowers, uppers)

    hull, lowers, uppers = pref_est_cache[current_node]
    target_skyline = path_skyline_at_node[target]

    # sky_prefs holds upper alpha bounds; a path's lower bound is the upper
    # bound of its predecessor (0.0 for the first), see SkyPrefsAtNode
    active_paths = []
    active_lowers = []
    active_uppers = []
    lower = 0.0
    for path, upper in zip(paths, sky_prefs):
        if not path.isPruned and not path.isExtended:
            active_paths.append(path)
            active_lowers.append(lower)
            active_uppers.append(upper)
        lower = upper
    if not active_paths:
        return

    path_lowers = np.array(active_lowers)
    path_uppers = np.array(active_uppers)

    lb = _lb_for_path_pref(hull, lowers, uppers, path_lowers, path_uppers)
    cost_matrix = np.array([p.cost for p in active_paths])
    est_costs = cost_matrix + lb

    for path, est_cost in zip(active_paths, est_costs):
        stats.dominance_checks += 1
        dominated, _ = cost_is_linearly_dominated(est_cost, target_skyline, stats)
        if dominated:
            path.isPruned = True


def expand_with_pref(
    current_node: int,
    skyline: list[PathLabel],
    adjacency: list[tuple[int, tuple[CostVector, ...]]],
    edge_prefs_from_node: EdgesPrefsFromNode,
    sky_prefs: SkyPrefsAtNode,
    cost_decimals: int | None,
) -> list[PathLabel]:

    expanded = []

    # Collect the active paths (neither extended nor pruned) once per node visit
    # instead of scanning the whole skyline for every outgoing edge.
    # In the merge below, an inactive path only advances the edge index past
    # edges with upper <= its own upper. Since path uppers are sorted, a run of
    # inactive paths reduces to one skip up to the upper of its last path
    # (skip_upper; -1.0 means no skip, all uppers are >= 0).
    active = []
    skip_upper = -1.0
    for path, path_upper in zip(skyline, sky_prefs):
        if path.isExtended or path.isPruned:
            skip_upper = path_upper
        else:
            active.append((path, path.cost, path_upper, skip_upper))
            skip_upper = -1.0

    if not active:
        return expanded

    edge_prefs_current_node = ensure_edge_prefs(
        current_node,
        adjacency,
        edge_prefs_from_node
    )

    _init_PathLabel = PathLabel
    append_to_expanded = expanded.append

    for (neighbor, cost), edge_uppers in zip(adjacency, edge_prefs_current_node):

        edge_idx = 0
        edge_prefs_len = len(edge_uppers)

        for path, (pc0, pc1), path_upper, skip_upper in active:

            while edge_idx < edge_prefs_len and edge_uppers[edge_idx] <= skip_upper:
                edge_idx += 1

            # pair the path with every edge interval it overlaps; on equal
            # uppers both advance, on edge_upper > path_upper only the path
            while edge_idx < edge_prefs_len:
                c0, c1 = cost[edge_idx]

                if cost_decimals is None:
                    new_cost = (pc0 + c0, pc1 + c1)
                else:
                    new_cost = (round(pc0 + c0, cost_decimals), round(pc1 + c1, cost_decimals))

                append_to_expanded(_init_PathLabel(neighbor, new_cost, edge_idx, path))

                edge_upper = edge_uppers[edge_idx]
                if edge_upper > path_upper:
                    break
                edge_idx += 1
                if edge_upper == path_upper:
                    break

    for path, _, _, _ in active:
        path.isExtended = True

    return expanded


def expand_advanced(state, current_node):
    ctx = state.extra

    return expand_with_pref(
        current_node,
        state.path_skyline_at_node[current_node],
        ctx.graph.adjacency[current_node],
        ctx.edge_prefs_from_node,
        ctx.sky_prefs_at_node[current_node],
        ctx.graph.cost_decimals,
    )


def _make_spire_ctx(graph):
    # Per-node structures are created lazily: edge prefs on first expansion
    # (None means not computed), skyline prefs on first insert. Allocating
    # them for all nodes up front is slow on large graphs.
    return ExpandContext(
        graph,
        edge_prefs_from_node=[None] * graph.n_nodes,
        sky_prefs_at_node=defaultdict(list),
    )


def spire(start, target, graph):
    if graph.k == 1:
        return blrsc(start, target, graph)
    else:
        ctx = _make_spire_ctx(graph)
        return _run_search(graph, start, target, expand_advanced, ctx)



def spire_pref_embed(start, target, graph):
    ctx = _make_spire_ctx(graph)
    return _run_search(graph, start, target, expand_advanced, ctx, pref_pruning_fn=forward_estimation_pruning_pref, seed_target=True)


def expand_with_pref_alpha(
    current_node: int,
    skyline: list[PathLabel],
    adjacency: list[tuple[int, tuple[CostVector, ...]]],
    edge_prefs_from_node: EdgesPrefsFromNode,
    sky_prefs: list[float],
    cost_decimals: int | None,
    given_alpha: AlphaInterval,
) -> list[PathLabel]:

    expanded = []

    alpha_lower = given_alpha.lower
    alpha_upper = given_alpha.upper
    skyline_len = len(skyline)

    # paths whose interval overlaps given_alpha: [path_start, path_end)
    # (sky_prefs holds upper bounds; the lower bound of path i is the upper
    # bound of path i-1, 0.0 for the first, see SkyPrefsAtNode)
    path_start = 0
    while path_start < skyline_len and sky_prefs[path_start] <= alpha_lower:
        path_start += 1
    path_end = path_start
    lower = sky_prefs[path_start - 1] if path_start else 0.0
    while path_end < skyline_len and lower < alpha_upper:
        lower = sky_prefs[path_end]
        path_end += 1

    # active paths in that range (see expand_with_pref for skip_upper)
    active = []
    skip_upper = -1.0
    for path_idx in range(path_start, path_end):
        path = skyline[path_idx]
        path_upper = sky_prefs[path_idx]
        if path.isExtended or path.isPruned:
            skip_upper = path_upper
        else:
            active.append((path, path.cost, path_upper, skip_upper))
            skip_upper = -1.0

    if not active:
        return expanded

    edge_prefs_current_node = ensure_edge_prefs(
        current_node,
        adjacency,
        edge_prefs_from_node
    )

    _init_PathLabel = PathLabel
    append_to_expanded = expanded.append

    for (neighbor, cost), edge_uppers in zip(adjacency, edge_prefs_current_node):

        edge_prefs_len = len(edge_uppers)

        # edges overlapping given_alpha: [edge_idx, edge_end) (lowers implied as for paths)
        edge_idx = 0
        while edge_idx < edge_prefs_len and edge_uppers[edge_idx] <= alpha_lower:
            edge_idx += 1
        edge_end = edge_idx
        lower = edge_uppers[edge_idx - 1] if edge_idx else 0.0
        while edge_end < edge_prefs_len and lower < alpha_upper:
            lower = edge_uppers[edge_end]
            edge_end += 1

        for path, (pc0, pc1), path_upper, skip_upper in active:

            while edge_idx < edge_end and edge_uppers[edge_idx] <= skip_upper:
                edge_idx += 1

            # pair the path with every edge interval it overlaps; on equal
            # uppers both advance, on edge_upper > path_upper only the path
            while edge_idx < edge_end:
                c0, c1 = cost[edge_idx]

                if cost_decimals is None:
                    new_cost = (pc0 + c0, pc1 + c1)
                else:
                    new_cost = (round(pc0 + c0, cost_decimals), round(pc1 + c1, cost_decimals))

                append_to_expanded(_init_PathLabel(neighbor, new_cost, edge_idx, path))

                edge_upper = edge_uppers[edge_idx]
                if edge_upper > path_upper:
                    break
                edge_idx += 1
                if edge_upper == path_upper:
                    break

    for path, _, _, _ in active:
        path.isExtended = True

    return expanded


class _AlphaCtx(ExpandContext):
    __slots__ = ("given_alpha",)

    def __init__(self, graph, given_alpha: AlphaInterval):
        # lazy, see _make_spire_ctx
        super().__init__(
            graph,
            edge_prefs_from_node=[None] * graph.n_nodes,
            sky_prefs_at_node=defaultdict(list),
        )
        self.given_alpha = given_alpha


def expand_advanced_alpha(state, current_node):
    ctx = state.extra

    return expand_with_pref_alpha(
        current_node,
        state.path_skyline_at_node[current_node],
        ctx.graph.adjacency[current_node],
        ctx.edge_prefs_from_node,
        ctx.sky_prefs_at_node[current_node],
        ctx.graph.cost_decimals,
        ctx.given_alpha,
    )


def spire_given_alpha(start, target, graph, given_alpha: AlphaInterval):
    ctx = _AlphaCtx(graph, given_alpha)
    raw_skyline, stats = _run_search(graph, start, target, expand_advanced_alpha, ctx)

    # keep the paths whose alpha interval [lower, upper] intersects given_alpha
    # (lower = upper bound of the predecessor, see SkyPrefsAtNode)
    sky_prefs = ctx.sky_prefs_at_node[target]
    filtered = []
    lower = 0.0
    for path, upper in zip(raw_skyline, sky_prefs):
        if lower <= given_alpha.upper and given_alpha.lower <= upper:
            filtered.append(path)
        lower = upper

    stats.skyline_size = len(filtered)

    return filtered, stats
