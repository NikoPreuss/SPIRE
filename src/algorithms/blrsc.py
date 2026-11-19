from src.data_structures.pathLabel import PathLabel
from src.algorithms.base import _run_search, ExpandContext


def expand_paths(path_skyline, adjacency_of_source_node, cost_decimals) -> list[PathLabel]:
    expanded_paths = []
    append = expanded_paths.append
    _init_PathLabel = PathLabel

    for path in path_skyline:
        if path.isExtended or path.isPruned:
            continue

        path_cost = path.cost

        for neighbor, costs in adjacency_of_source_node:
            for i, cost in enumerate(costs):
                if cost_decimals is None:
                    new_cost = (path_cost[0] + cost[0], path_cost[1] + cost[1])
                else:
                    new_cost = (
                        round(path_cost[0] + cost[0], cost_decimals),
                        round(path_cost[1] + cost[1], cost_decimals),
                    )
                append(_init_PathLabel(neighbor, new_cost, i, path))

        path.isExtended = True

    return expanded_paths


def expand_basic(state, current_node):
    return expand_paths(
        state.path_skyline_at_node[current_node],
        state.extra.graph.adjacency[current_node],
        state.extra.graph.cost_decimals,
    )


# Linear Path Skyline Computation in Bicriteria Networks - Shekelyan et al. DSFAA14
def blrsc(start, target, graph):
    ctx = ExpandContext(graph)
    return _run_search(graph, start, target, expand_basic, ctx)
