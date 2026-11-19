from __future__ import annotations

import pickle

import xarray as xr

from src.benchmarking.paths import GRAPHS_DIR, graph_path, atomic_pickle_dump

from src.domains.ocean.atlantic_map_data import atlantic_map_poly
from src.domains.ocean.generateOceanGraph import (
    generate_ocean_graph,
    generate_edge_costs_inplace,
)
from src.domains.street.dimacs import load_dimacs_raw_street_graph, add_dimacs_edge_costs


def load_or_create_atlantic_graph(
    *,
    root_path,
    resolution: int,
    speeds: list[float],
):

    k = len(speeds)

    path = graph_path(
        "atlantic",
        resolution,
        k,
    )

    if path.exists():

        print(
            f"Loading graph: {path.name}"
        )

        with path.open("rb") as f:
            return pickle.load(f)

    print(
        f"Generating graph: {path.name}"
    )

    ocean_data_path = (
        root_path /
        "data" /
        "xdataset.nc"
    )

    ocean_data = xr.open_dataset(
        ocean_data_path
    ).isel(time=0)

    graph = generate_ocean_graph(
        ocean_data,
        resolution,
        atlantic_map_poly,
    )

    generate_edge_costs_inplace(
        graph,
        ocean_data,
        speeds,
    )

    graph.reversed()  # pre-populate cache so it is stored with the graph
    atomic_pickle_dump(graph, path)

    return graph


def load_or_create_dimacs_street_graph(
    *,
    family: str,
    dimacs_name: str,
    k: int,
):
    """Cost-annotated street graph built from a 9th DIMACS Challenge instance
    (see src.domains.street.dimacs).

    The raw topology is cached under "<family>_raw.pkl", the graph per k
    under "<family>_k<k>.pkl" (costs see add_dimacs_edge_costs()).
    """
    path = graph_path(family, None, k)

    if path.exists():
        print(f"Loading graph: {path.name}")
        with path.open("rb") as f:
            return pickle.load(f)

    raw_path = GRAPHS_DIR / f"{family}_raw.pkl"
    if raw_path.exists():
        print(f"Loading raw street graph: {raw_path.name}")
        with raw_path.open("rb") as f:
            raw = pickle.load(f)
    else:
        raw = load_dimacs_raw_street_graph(
            dimacs_name, cache_dir=GRAPHS_DIR / "_dimacs_raw_cache"
        )
        atomic_pickle_dump(raw, raw_path)
        print(f"Saved raw street graph: {raw_path.name}")

    print(f"Generating graph: {path.name}")
    graph = add_dimacs_edge_costs(raw, k)

    graph.reversed()  # pre-populate cache so it is stored with the graph
    atomic_pickle_dump(graph, path)

    return graph
