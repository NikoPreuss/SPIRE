from __future__ import annotations

import pickle
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from benchmarking.paths import atomic_pickle_dump


@dataclass(slots=True, frozen=True)
class QueryInstance:
    source: int
    target: int
    hop_distance: int
    bucket_target: int


@dataclass(slots=True)
class BenchmarkQueries:
    graph_name: str
    estimated_diameter: int
    buckets: dict[int, list[QueryInstance]]


def bfs_hop_distances(graph, source: int) -> list[int]:
    n = graph.n_nodes

    dist = [-1] * n
    dist[source] = 0

    q = deque([source])

    while q:
        u = q.popleft()

        for v, _ in graph.adjacency[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)

    return dist


def estimate_diameter(
    graph,
    n_samples: int = 100,
    rng: random.Random | None = None,
) -> int:
    rng = rng or random.Random()

    max_distance = 0

    for _ in range(n_samples):
        source = rng.randrange(graph.n_nodes)

        dist = bfs_hop_distances(graph, source)

        farthest = max(d for d in dist if d >= 0)

        max_distance = max(max_distance, farthest)

    return max_distance


def create_query_buckets(
    graph,
    graph_name: str,
    pairs_per_bucket: int = 50,
    diameter_samples: int = 100,
    bucket_percentages: tuple[float, ...] = (
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
    ),
    tolerance_fraction: float = 0.05,
    rng_seed: int = 42,
) -> BenchmarkQueries:

    rng = random.Random(rng_seed)

    diameter = estimate_diameter(
        graph,
        n_samples=diameter_samples,
        rng=random.Random(0),
    )

    target_distances = [
        max(1, round(diameter * p))
        for p in bucket_percentages
    ]

    buckets: dict[int, list[QueryInstance]] = {
        d: []
        for d in target_distances
    }

    used_pairs: set[tuple[int, int]] = set()

    while True:

        done = all(
            len(bucket) >= pairs_per_bucket
            for bucket in buckets.values()
        )

        if done:
            break

        source = rng.randrange(graph.n_nodes)

        dist = bfs_hop_distances(graph, source)

        for target_hops in target_distances:

            bucket = buckets[target_hops]

            if len(bucket) >= pairs_per_bucket:
                continue

            tolerance = max(
                1,
                round(target_hops * tolerance_fraction)
            )

            candidates = [
                node
                for node, hops in enumerate(dist)
                if (
                    hops >= 0
                    and abs(hops - target_hops) <= tolerance
                    and node != source
                )
            ]

            if not candidates:
                continue

            target = rng.choice(candidates)

            pair = (source, target)

            if pair in used_pairs:
                continue

            used_pairs.add(pair)

            bucket.append(
                QueryInstance(
                    source=source,
                    target=target,
                    hop_distance=dist[target],
                    bucket_target=target_hops,
                )
            )

    return BenchmarkQueries(
        graph_name=graph_name,
        estimated_diameter=diameter,
        buckets=buckets,
    )


def save_query_buckets(
    queries: BenchmarkQueries,
    filepath: str | Path,
) -> None:

    atomic_pickle_dump(queries, Path(filepath))


def load_query_buckets(
    filepath: str | Path,
) -> BenchmarkQueries:

    filepath = Path(filepath)

    with filepath.open("rb") as f:
        return pickle.load(f)


def print_summary(
    queries: BenchmarkQueries,
) -> None:

    print()
    print("Graph:", queries.graph_name)
    print("Estimated diameter:", queries.estimated_diameter)

    for bucket_target in sorted(queries.buckets):

        bucket = queries.buckets[bucket_target]

        if not bucket:
            continue

        hops = [q.hop_distance for q in bucket]

        print(
            f"target={bucket_target:4d} "
            f"count={len(bucket):3d} "
            f"min={min(hops):4d} "
            f"avg={sum(hops)/len(hops):7.2f} "
            f"max={max(hops):4d}"
        )