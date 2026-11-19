from __future__ import annotations

from benchmarking.paths import graph_name, query_path_v2
from benchmarking.experiment import SAMPLING_SEEDS

from benchmarking.query_buckets import (
    create_query_buckets,
    load_query_buckets,
    save_query_buckets,
)


def load_or_create_queries_v2(
    *,
    graph,
    graph_family: str,
    resolution: int | None,
    k: int,
    sampling_id: int,
):
    path = query_path_v2(graph_family, resolution, k, sampling_id)

    if path.exists():
        print(f"Loading queries: {path.name}")
        return load_query_buckets(path)

    print(f"Generating queries: {path.name}")

    queries = create_query_buckets(
        graph,
        graph_name=graph_name(graph_family, resolution, k),
        rng_seed=SAMPLING_SEEDS[sampling_id],
    )

    save_query_buckets(queries, path)
    return queries
