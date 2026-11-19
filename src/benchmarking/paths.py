import os
import pickle
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"

GRAPHS_DIR = DATA_DIR / "graphs"
QUERIES_DIR = DATA_DIR / "queries"
RESULTS_DIR = DATA_DIR / "benchmark_results"


for directory in (
    GRAPHS_DIR,
    QUERIES_DIR,
    RESULTS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


def atomic_pickle_dump(obj, path: Path) -> None:
    """Pickle obj to path via a temporary file and an atomic rename, so an
    interrupted write never leaves a truncated pickle."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def graph_name(
    graph_family: str,
    resolution: int | None,
    k: int,
) -> str:
    if resolution is None:
        return f"{graph_family}_k{k}"
    return f"{graph_family}_res{resolution}_k{k}"


def graph_path(
    graph_family: str,
    resolution: int | None,
    k: int,
) -> Path:
    return (
        GRAPHS_DIR /
        f"{graph_name(graph_family, resolution, k)}.pkl"
    )


def query_path_v2(
    graph_family: str,
    resolution: int | None,
    k: int,
    sampling_id: int,
) -> Path:
    return (
        QUERIES_DIR /
        f"{graph_name(graph_family, resolution, k)}_s{sampling_id}_queries.pkl"
    )


def result_path_v2(
    experiment_id: str,
    algorithm_name: str,
    graph_family: str,
    resolution: int | None,
    k: int,
    sampling_id: int,
) -> Path:
    experiment_dir = RESULTS_DIR / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return (
        experiment_dir /
        f"{algorithm_name}_{graph_family}_res{resolution}_k{k}_s{sampling_id}.csv"
    )