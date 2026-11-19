"""Loader for the 9th DIMACS Implementation Challenge USA road networks.

Each instance is a pair of graphs with the same topology and node ids:
  - USA-road-d.<NAME>.gr.gz: edge weight = distance in metres
  - USA-road-t.<NAME>.gr.gz: edge weight = distance / a road-category speed
    factor (1.0 / 0.8 / 0.6 / 0.4, a relative unit, not km/h)

The ratio distance / time is stored as max_speed in the RawStreetGraph.
add_dimacs_edge_costs() snaps it to its road category and gives all edges
of a category proportional costs. Node coordinates (.co.gz) are not used.
"""
from __future__ import annotations

import gzip
import io
import time
import urllib.request
from pathlib import Path

import numpy as np

from src.data_structures.graph import Graph
from src.domains.street.raw_street_graph import RawStreetGraph

DIMACS_BASE_URL = "http://www.diag.uniroma1.it/challenge9/data"

# Road-category speed factors of the travel-time graphs. length/time recovers
# them only up to the integer rounding of the .gr weights (within 0.3% for
# edges >= 200 m, up to ~40% under 10 m), so each edge is snapped to the nearest.
DIMACS_SPEED_CLASSES = (1.0, 0.8, 0.6, 0.4)

# Integer scale of the per-class base cost vectors. 10**4 is the smallest
# power of ten that keeps all k <= 20 levels of every class strictly convex
# after rounding; 10**5 adds headroom. Path costs stay below ~1e13, within
# float64's exact integer range used by the embedding.
DIMACS_COST_SCALE = 10**5


def _class_base_costs(k: int) -> dict[float, tuple[tuple[int, int], ...]]:
    """Per speed class, the k integer (time, energy) cost vectors per unit
    length, speeds evenly spaced over [0.5*c, c]."""
    return {
        c: tuple(
            (round(DIMACS_COST_SCALE / v), round(DIMACS_COST_SCALE * v * v))
            for v in np.linspace(0.5 * c, c, k)
        )
        for c in DIMACS_SPEED_CLASSES
    }


def add_dimacs_edge_costs(raw: RawStreetGraph, k: int) -> Graph:
    """Cost-annotated Graph for a DIMACS RawStreetGraph: each edge gets
    length * base, where base is its road class's k integer cost vectors.

    Edges of one road class get proportional costs.
    """
    bases = _class_base_costs(k)
    classes = np.array(DIMACS_SPEED_CLASSES)
    cost_edges = []
    for u, v, length_m, max_spd in raw.edges:
        base = bases[float(classes[np.argmin(np.abs(classes - max_spd))])]
        length = int(length_m)  # .gr distances are integers
        cost_edges.append((u, v, tuple((length * bt, length * be) for bt, be in base)))
    graph = Graph(cost_edges)
    graph.k = k
    graph.cost_decimals = None  # exact ints, no per-step rounding
    return graph

# name -> (# nodes, # arcs) from the challenge's instance table, for a sanity check.
DIMACS_INSTANCES = {
    "NY": (264_346, 733_846),
    "BAY": (321_270, 800_172),
    "COL": (435_666, 1_057_066),
    "FLA": (1_070_376, 2_712_798),
    "NW": (1_207_945, 2_840_208),
    "NE": (1_524_453, 3_897_636),
    "CAL": (1_890_815, 4_657_742),
}


def _download(url: str, dest: Path, *, max_attempts: int = 5, attempt_timeout: int = 60) -> None:
    """HTTP GET of `url` to `dest` with a few retries; skipped if `dest` exists."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=attempt_timeout) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(dest)
            return
        except Exception as exc:
            last_exc = exc
            print(f"    attempt {attempt}/{max_attempts} failed downloading {url}: "
                  f"{type(exc).__name__}: {exc}")
            time.sleep(2)
    raise RuntimeError(f"Failed to download {url} after {max_attempts} attempts") from last_exc


def _parse_gr(path: Path) -> tuple[int, dict[tuple[int, int], int]]:
    """Parse a .gr(.gz) file into (n_nodes, {(u, v): weight}), 0-indexed."""
    n_nodes = 0
    weights: dict[tuple[int, int], int] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("c") or not line.strip():
                continue
            if line.startswith("p"):
                # "p sp <n_nodes> <n_arcs>"
                n_nodes = int(line.split()[2])
                continue
            if line.startswith("a"):
                _, u, v, w = line.split()
                weights[(int(u) - 1, int(v) - 1)] = int(w)
    return n_nodes, weights


def download_dimacs_raw(name: str, cache_dir: Path) -> tuple[Path, Path]:
    """Download (if not already cached) the distance and travel-time graph
    files for one DIMACS instance. Returns their local paths."""
    d_path = cache_dir / f"USA-road-d.{name}.gr.gz"
    t_path = cache_dir / f"USA-road-t.{name}.gr.gz"
    _download(f"{DIMACS_BASE_URL}/USA-road-d/USA-road-d.{name}.gr.gz", d_path)
    _download(f"{DIMACS_BASE_URL}/USA-road-t/USA-road-t.{name}.gr.gz", t_path)
    return d_path, t_path


def load_dimacs_raw_street_graph(name: str, cache_dir: Path) -> RawStreetGraph:
    """Build a RawStreetGraph for one DIMACS instance (e.g. "BAY", "COL", "NY").

    Downloads the distance/time file pair (cached under cache_dir), matches
    arcs by (u, v) and sets max_speed = distance / time. Arcs missing from
    the time file or with a zero time weight are dropped and counted.
    """
    d_path, t_path = download_dimacs_raw(name, cache_dir)

    print(f"  parsing {d_path.name} and {t_path.name}...")
    n_nodes_d, dist = _parse_gr(d_path)
    n_nodes_t, time_ = _parse_gr(t_path)
    if n_nodes_d != n_nodes_t:
        raise ValueError(
            f"DIMACS {name}: node count mismatch between distance ({n_nodes_d}) "
            f"and travel-time ({n_nodes_t}) graphs"
        )

    edges: list[tuple[int, int, float, float]] = []
    n_dropped = 0
    for (u, v), length_m in dist.items():
        t = time_.get((u, v))
        if not t:  # missing or zero: no speed
            n_dropped += 1
            continue
        edges.append((u, v, float(length_m), length_m / t))

    if n_dropped:
        print(f"  dropped {n_dropped} arc(s) with no matching/zero travel-time weight")

    expected = DIMACS_INSTANCES.get(name)
    if expected:
        exp_nodes, exp_arcs = expected
        if n_nodes_d != exp_nodes or len(dist) != exp_arcs:
            print(f"  NOTE: parsed {n_nodes_d} nodes / {len(dist)} arcs, "
                  f"expected {exp_nodes} nodes / {exp_arcs} arcs from the challenge's own table")

    return RawStreetGraph(edges=edges, n_nodes=n_nodes_d)
