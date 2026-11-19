"""Build all graph and query files of the benchmark before running it.

Graphs and queries as configured in benchmarking.experiment_r1: Atlantic
ocean (H3 resolutions 3/4/5) and the DIMACS instances NY/BAY/COL/FLA/NW/NE,
each for every k, with 3 query samplings of 350 queries. Existing files are
reused. Ocean graphs need data/xdataset.nc (CMEMS ocean current, wave and
wind data); DIMACS files are downloaded to data/graphs/_dimacs_raw_cache/.

Run from the project root:
    python src/main_build_data.py
    python src/main_build_data.py --only ocean   # ocean graphs/queries only
    python src/main_build_data.py --only dimacs  # DIMACS graphs/queries only
"""
import argparse
import sys
from pathlib import Path

# project root for `from src.X import Y`, src/ for `from X import Y`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarking.graph_cache import load_or_create_atlantic_graph, load_or_create_dimacs_street_graph
from benchmarking.query_cache import load_or_create_queries_v2
from benchmarking.experiment_r1 import (
    OCEAN_GRAPH_FAMILY,
    OCEAN_RESOLUTIONS,
    DIMACS_FAMILIES,
    K_VALUES,
)
from benchmarking.experiment import SAMPLING_IDS

ROOT_PATH = Path(__file__).resolve().parents[1]


def generate_speeds(k: int) -> list[float]:
    from benchmarking.experiment_r1 import OCEAN_MIN_SPEED, OCEAN_MAX_SPEED
    import numpy as np
    step = (OCEAN_MAX_SPEED - OCEAN_MIN_SPEED) / (k + 1.0)
    return np.arange(OCEAN_MIN_SPEED + step, OCEAN_MAX_SPEED, step)[:k].tolist()


def build_ocean() -> None:
    print("=== Ocean graphs and queries ===")
    for res in OCEAN_RESOLUTIONS:
        for k in K_VALUES:
            print(f"  res={res} k={k}")
            graph = load_or_create_atlantic_graph(
                root_path=ROOT_PATH, resolution=res, speeds=generate_speeds(k)
            )
            n_edges = sum(len(adj) for adj in graph.adjacency)
            print(f"    {graph.n_nodes} nodes, {n_edges} edges")
            for sid in SAMPLING_IDS:
                queries = load_or_create_queries_v2(
                    graph=graph, graph_family=OCEAN_GRAPH_FAMILY, resolution=res, k=k, sampling_id=sid,
                )
                print(f"    sampling {sid}: diameter~{queries.estimated_diameter}, "
                      f"{sum(len(b) for b in queries.buckets.values())} queries")


def build_dimacs() -> None:
    print("=== DIMACS graphs and queries ===")
    for name, family in DIMACS_FAMILIES.items():
        for k in K_VALUES:
            print(f"  {name} ({family}) k={k}")
            graph = load_or_create_dimacs_street_graph(family=family, dimacs_name=name, k=k)
            n_edges = sum(len(adj) for adj in graph.adjacency)
            print(f"    {graph.n_nodes} nodes, {n_edges} edges")
            for sid in SAMPLING_IDS:
                queries = load_or_create_queries_v2(
                    graph=graph, graph_family=family, resolution=None, k=k, sampling_id=sid,
                )
                print(f"    sampling {sid}: diameter~{queries.estimated_diameter}, "
                      f"{sum(len(b) for b in queries.buckets.values())} queries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["ocean", "dimacs"], default=None,
                         help="Build only this domain (default: both).")
    args = parser.parse_args()

    if args.only in (None, "ocean"):
        build_ocean()
    if args.only in (None, "dimacs"):
        build_dimacs()

    print("Done.")
