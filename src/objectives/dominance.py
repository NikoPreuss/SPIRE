from src.objectives.preference import update_alpha_ranges


def _is_linearly_dominated(left, mid, right, stats=None):
    """Check whether mid is linearly dominated by left and right.

    Expects three cost pairs sorted by the second component. A mid exactly on the
    line between left and right counts as dominated (its alpha interval would be empty).
    """
    if stats is not None:
        stats.dominance_checks += 1
    d_x = left[0] - right[0]
    d_y = left[1] - right[1]
    return d_y * mid[0] - d_x * mid[1] - d_y * right[0] + d_x * right[1] <= 0.0


def cost_is_linearly_dominated(candidate_path_cost, skyline_paths, stats=None):
    """Check whether candidate_path_cost is linearly dominated by skyline_paths.

    skyline_paths is a linear skyline sorted by the second cost component.
    Returns (dominated, insertion index that keeps skyline_paths sorted).
    """

    # empty skyline
    if not skyline_paths:
        return False, 0

    c0, c1 = candidate_path_cost
    n = len(skyline_paths)

    lo = 0
    hi = n

    # Binary search for insert idx on cost[1]
    while lo < hi:
        mid = (lo + hi) // 2
        if skyline_paths[mid].cost[1] < c1:
            lo = mid + 1
        else:
            hi = mid
    idx = lo

    # candidate_route is minimal in dimension 1
    if idx == 0:
        if stats is not None:
            stats.dominance_checks += 1
        s0, s1 = skyline_paths[0].cost
        # can only be dominated by the first skyline route on a tie in dimension 1
        return not (c0 < s0 or c1 < s1), idx

    # candidate_route is maximal in dimension 1
    elif idx == n:
        if stats is not None:
            stats.dominance_checks += 1
        # is candidate_route minimal in dimension 0?
        return c0 >= skyline_paths[-1].cost[0], idx

    # candidate is between two skyline routes
    left = skyline_paths[idx - 1].cost
    right = skyline_paths[idx].cost

    return _is_linearly_dominated(left, (c0, c1), right, stats), idx


def _delete_skyline_entry(
        skyline_paths,
        node,
        idx,
        context,
):
    del skyline_paths[idx]

    if context.sky_prefs_at_node is not None:
        del context.sky_prefs_at_node[node][idx]


def clean(insert_path, skyline_paths, insert_index, context, stats=None):
    node = insert_path.node

    cost = insert_path.cost
    length = len(skyline_paths)

    while (
            insert_index < length
            and cost[0] <= skyline_paths[insert_index].cost[0]
    ):
        _delete_skyline_entry(
            skyline_paths,
            node,
            insert_index,
            context,
        )
        length -= 1

    left = cost
    while insert_index + 1 < length:
        mid = skyline_paths[insert_index].cost
        right = skyline_paths[insert_index + 1].cost

        if _is_linearly_dominated(left, mid, right, stats):
            _delete_skyline_entry(
                skyline_paths,
                node,
                insert_index,
                context,
            )
            length -= 1
        else:
            break

    right = cost
    while insert_index - 2 >= 0:
        left = skyline_paths[insert_index - 2].cost
        mid = skyline_paths[insert_index - 1].cost

        if _is_linearly_dominated(left, mid, right, stats):
            _delete_skyline_entry(
                skyline_paths,
                node,
                insert_index - 1,
                context,
            )
            length -= 1
            insert_index -= 1
        else:
            break

    return insert_index


def skyline_insert(skyline, path, context, stats=None):
    dominated, idx = cost_is_linearly_dominated(path.cost, skyline, stats)
    if not dominated:
        idx = clean(path, skyline, idx, context, stats)

        # pref based case - update alphas
        if context.sky_prefs_at_node is not None:
            prefs = context.sky_prefs_at_node[path.node]
            prefs.insert(idx, update_alpha_ranges(skyline, prefs, path, idx))
        skyline.insert(idx, path)
    return dominated


def assert_is_skyline(skyline):
    for i, p in enumerate(skyline):
        for j, q in enumerate(skyline):
            if i == j:
                continue

            dominated, _ = cost_is_linearly_dominated(
                p.cost,
                [q]
            )
            assert not dominated, (
                f"Label {p.cost} is dominated by {q.cost}"
            )


