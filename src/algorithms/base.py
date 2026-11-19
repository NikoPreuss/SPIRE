from dataclasses import dataclass
from time import perf_counter

import numpy as np

from src.data_structures.uniquePrioQ import UniquePriorityQueue
from src.data_structures.pathLabel import PathLabel
from src.objectives.dominance import cost_is_linearly_dominated, skyline_insert
from src.data_structures.embedding import (
    create_query_embedding,
    calculate_network_distance_estimations,
    calculate_pref_network_distance_estimations,
)


class SearchState:
    __slots__ = (
        "path_skyline_at_node",
        "best_score_at_node",
        "forward_est_cache",
        "stats",
        "extra"
    )

    def __init__(self, n_nodes, extra, stats):
        _INF = float("inf")

        self.path_skyline_at_node = [[] for _ in range(n_nodes)]
        self.best_score_at_node = [_INF] * n_nodes
        self.forward_est_cache = {}

        self.stats = stats
        self.extra = extra


class ExpandContext:
    __slots__ = (
        "graph",
        "edge_prefs_from_node",
        "sky_prefs_at_node"
    )

    def __init__(
            self,
            graph,
            edge_prefs_from_node=None,
            sky_prefs_at_node=None
    ):
        self.graph = graph
        self.edge_prefs_from_node = edge_prefs_from_node
        self.sky_prefs_at_node = sky_prefs_at_node


@dataclass(slots=True)
class SearchStats:
    runtime_ms: float = 0.0
    embedding_build_ms: float = 0.0

    generated_labels: int = 0
    seeded_labels: int = 0

    nodes_visited: int = 0

    dominance_checks: int = 0

    queue_pushes: int = 0
    queue_pops: int = 0

    skyline_size: int = 0


def score(cost):
    return cost[0] + cost[1]


def forward_estimation_pruning(
        forward_est: np.ndarray,
        current_node: int,
        target: int,
        path_skyline_at_node: list,
        stats: SearchStats,
) -> None:
    paths = path_skyline_at_node[current_node]
    if not paths:
        return

    active_paths = [
        p for p in paths
        if not p.isPruned and not p.isExtended
    ]

    if not active_paths:
        return

    cost_matrix = np.stack(
        [p.cost for p in active_paths],
        axis=0
    )

    est_costs = cost_matrix + forward_est

    skyline = path_skyline_at_node[target]

    for path, est_cost in zip(active_paths, est_costs):

        stats.dominance_checks += 1

        dominated, _ = cost_is_linearly_dominated(
            est_cost,
            skyline,
            stats,
        )

        if dominated:
            path.isPruned = True



def _seed_target_skyline(routes, initial, target_skyline, ctx, cost_decimals, stats):
    """Insert the start-target routes found by the backward searches into the target skyline.

    This makes forward pruning effective from the first pop. Each route becomes a
    label chain at its fixed speed index, with costs accumulated as in the expand functions.
    """
    for speed_idx, steps in routes:
        if not steps:
            continue
        label = initial
        for node, (c0, c1) in steps:
            pc0, pc1 = label.cost
            if cost_decimals is None:
                new_cost = (pc0 + c0, pc1 + c1)
            else:
                new_cost = (round(pc0 + c0, cost_decimals), round(pc1 + c1, cost_decimals))
            label = PathLabel(node, new_cost, speed_idx, label)
        skyline_insert(target_skyline, label, ctx, stats)
        stats.seeded_labels += 1


def _run_search(
        graph,
        start,
        target,
        expand_fn,
        ctx,
        embedding=None,
        pref_pruning_fn=None,
        seed_target=False,
):
    start_time = perf_counter()

    stats = SearchStats()

    state = SearchState(
        graph.n_nodes,
        extra=ctx,
        stats=stats,
    )

    pq = UniquePriorityQueue()

    pq.put((0, start))
    stats.queue_pushes += 1

    initial = PathLabel(
        start,
        (0, 0),
        -1,
        None
    )

    skyline_insert(
        state.path_skyline_at_node[start],
        initial,
        ctx
    )

    embedding_start = perf_counter()
    routes = ()
    if embedding is None:
        embedding, routes = create_query_embedding(graph.reversed(), target, start, pref_based=pref_pruning_fn is not None)
    if seed_target:
        _seed_target_skyline(routes, initial, state.path_skyline_at_node[target], ctx, graph.cost_decimals, stats)
    stats.embedding_build_ms = (perf_counter() - embedding_start) * 1000.0

    node_visited = [False] * graph.n_nodes
    pref_est_cache: dict = {}

    def _get_forward_est(node):
        cache = state.forward_est_cache
        if node not in cache:
            cache[node] = (
                calculate_network_distance_estimations(
                    embedding,
                    node,
                    target,
                )
            )
        return cache[node]

    def _get_raw_pref_lb(node):
        return calculate_pref_network_distance_estimations(embedding, node, target)

    while not pq.empty():

        _, current_node = pq.get()
        stats.queue_pops += 1
        if not node_visited[current_node]:
            stats.nodes_visited += 1
            node_visited[current_node] = True

        state.best_score_at_node[current_node] = float("inf")

        if state.path_skyline_at_node[target]:
            if pref_pruning_fn is not None:
                pref_pruning_fn(
                    pref_est_cache,
                    _get_raw_pref_lb,
                    current_node,
                    target,
                    state.path_skyline_at_node,
                    ctx.sky_prefs_at_node,
                    stats,
                )
            else:
                forward_estimation_pruning(
                    _get_forward_est(current_node),
                    current_node,
                    target,
                    state.path_skyline_at_node,
                    stats,
                )

        expanded_paths = expand_fn(
            state,
            current_node,
        )

        stats.generated_labels += len(expanded_paths)

        for p in expanded_paths:

            next_node = p.node

            skyline = (
                state.path_skyline_at_node[next_node]
            )

            dominated = skyline_insert(
                skyline,
                p,
                ctx,
                stats,
            )

            if dominated:
                continue

            label_score = score(
                p.cost + _get_forward_est(next_node)
            )

            if label_score < state.best_score_at_node[next_node]:
                state.best_score_at_node[next_node] = label_score

            if next_node != target:
                pq.put((label_score, next_node))
                stats.queue_pushes += 1

    stats.runtime_ms = (perf_counter() - start_time) * 1000.0

    stats.skyline_size = len(state.path_skyline_at_node[target])

    return (
        state.path_skyline_at_node[target],
        stats,
    )
