from dataclasses import dataclass

from src.data_structures.pathLabel import PathLabel
from src.data_structures.graph import CostVector


# Not frozen because frozen dataclasses are slower to construct; treat instances as immutable.
@dataclass(slots=True)
class AlphaInterval:
    lower: float
    upper: float


# The alpha intervals of a node's path skyline, and those of an edge's speed
# trade-offs, always partition [0, 1] in order: interval i is
# [upper[i-1], upper[i]] with upper[-1] := 0.0 and the last upper = 1.0. So only
# the upper bounds are stored, as plain floats, which (unlike AlphaInterval
# objects) are not tracked by the garbage collector.

# sky_prefs_at_node[u]: upper alpha bound of each path in u's skyline (parallel to the skyline list)
SkyPrefsAtNode = list[list[float]]

# edge_prefs_from_node[u][i]: upper alpha bounds of the speed trade-offs of u's i-th adjacency entry
# (None until computed)
EdgePrefs = tuple[float, ...]
EdgesPrefsFromNode = list[list[EdgePrefs] | None]

# ratio between the units of the first and the second cost component
COST_UNIT_RATIO = 1


import math

def alpha_border(
    costs1: tuple[float, float],
    costs2: tuple[float, float]
) -> float:

    c1_a, c1_b = costs1
    c2_a, c2_b = costs2

    r = COST_UNIT_RATIO

    delta_a = (c1_a - c2_a) * r
    delta_b = c2_b - c1_b

    denominator = delta_a + delta_b

    if denominator == 0.0:
        raise ValueError(
            "alpha_border is undefined because the denominator is zero "
            f"(costs1={costs1}, costs2={costs2}, ratio={r})"
        )

    alpha = delta_b / denominator

    # sanity checks as asserts, so python -O removes them
    assert math.isfinite(alpha), f"Computed non-finite alpha={alpha} (costs1={costs1}, costs2={costs2}, ratio={r})"
    assert 0.0 <= alpha <= 1.0, f"Expected alpha in [0, 1], got {alpha} (costs1={costs1}, costs2={costs2})"

    return alpha


def update_alpha_ranges(
    skyline: list[PathLabel],
    prefs: list[float],
    new_path: PathLabel,
    insert_idx: int,
) -> float:
    """Update the neighboring alpha ranges for an insertion into a skyline.

    prefs holds the upper alpha bounds of the skyline (see SkyPrefsAtNode).
    Returns the upper bound of the new path; the lower bounds follow from the partition.
    """

    skyline_size = len(skyline)
    # empty
    if skyline_size == 0:
        return 1.0

    # alpha_border is inlined below with the same operation order, so the
    # borders are bit-identical
    new_a, new_b = new_path.cost

    # leftmost
    if insert_idx == 0:
        right_a, right_b = skyline[0].cost
        delta_b = right_b - new_b
        border = delta_b / ((new_a - right_a) * COST_UNIT_RATIO + delta_b)

        # new path [0, border], right neighbour [border, prefs[0]]
        return border
    # rightmost
    if insert_idx == skyline_size:
        left_a, left_b = skyline[-1].cost
        delta_b = new_b - left_b
        border = delta_b / ((left_a - new_a) * COST_UNIT_RATIO + delta_b)

        # left neighbour [.., border], new path [border, 1]
        prefs[-1] = border

        return 1.0

    # two neighbours
    left_a, left_b = skyline[insert_idx - 1].cost
    delta_b = new_b - left_b
    left_border = delta_b / ((left_a - new_a) * COST_UNIT_RATIO + delta_b)

    right_a, right_b = skyline[insert_idx].cost
    delta_b = right_b - new_b
    right_border = delta_b / ((new_a - right_a) * COST_UNIT_RATIO + delta_b)

    # left neighbour [.., left_border], new path [left_border, right_border],
    # right neighbour [right_border, prefs[insert_idx]]
    prefs[insert_idx - 1] = left_border

    return right_border


def ensure_edge_prefs(
        node: int,
        adjacency,
        edges_prefs: EdgesPrefsFromNode,
) -> list[EdgePrefs]:
    if not edges_prefs[node]:
        edges_prefs[node] = [
            alpha_uppers(costs)
            for _, costs in adjacency
        ]
    assert len(adjacency) == len(edges_prefs[node])
    return edges_prefs[node]


def alpha_ranges(
    costs: tuple[CostVector, ...]
) -> tuple[AlphaInterval, ...]:
    """Return the alpha interval of each skyline cost vector, in the same order."""

    n = len(costs)

    if n == 0:
        return ()

    if n == 1:
        return (AlphaInterval(0.0, 1.0),)

    intervals: list[AlphaInterval] = []

    lower = 0.0
    upper = 0.0

    for i in range(1, n):
        # identical cost vectors have no crossing point (alpha_border's
        # denominator is 0); they get a zero-width interval
        if costs[i - 1] == costs[i]:
            upper = lower
        else:
            upper = alpha_border(costs[i-1], costs[i])
        intervals.append(AlphaInterval(lower, upper))
        lower = upper

    intervals.append(AlphaInterval(upper, 1.0))

    return tuple(intervals)


def alpha_uppers(
    costs: tuple[CostVector, ...]
) -> tuple[float, ...]:
    """Upper bounds of alpha_ranges(costs), without creating AlphaInterval objects."""

    n = len(costs)

    if n == 0:
        return ()

    uppers: list[float] = []

    upper = 0.0

    for i in range(1, n):
        if costs[i - 1] != costs[i]:
            upper = alpha_border(costs[i-1], costs[i])
        uppers.append(upper)

    uppers.append(1.0)

    return tuple(uppers)


def _assert_pref_invariants(node, skyline, ctx):

    prefs = ctx.sky_prefs_at_node[node]

    assert len(skyline) == len(prefs)

    if not prefs:
        return

    # lower bounds are implied (see SkyPrefsAtNode); check order and the last upper
    assert abs(prefs[-1] - 1.0) < 1e-12

    lower = 0.0
    for upper in prefs:
        assert lower <= upper
        lower = upper


def _assert_alpha_semantics(node, skyline, ctx):

    prefs = ctx.sky_prefs_at_node[node]

    assert len(skyline) == len(prefs)

    if not skyline:
        return

    for i, path in enumerate(skyline):

        lower = prefs[i - 1] if i > 0 else 0.0

        alpha = (lower + prefs[i]) * 0.5

        my_cost = path.cost

        my_score = (
            alpha * my_cost[0]
            + (1.0 - alpha) * my_cost[1]
        )

        for j, other in enumerate(skyline):

            if i == j:
                continue

            other_score = (
                alpha * other.cost[0]
                + (1.0 - alpha) * other.cost[1]
            )

            assert (
                my_score <= other_score + 1e-12
            ), (
                f"Alpha semantics violated at node {node}\n"
                f"path_idx={i}, other_idx={j}\n"
                f"alpha={alpha}\n"
                f"interval=[{lower}, {prefs[i]}]\n"
                f"path_cost={path.cost}\n"
                f"other_cost={other.cost}\n"
                f"path_score={my_score}\n"
                f"other_score={other_score}"
            )
