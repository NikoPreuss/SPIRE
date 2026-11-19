"""Shared data access and graph configuration for the figure and table scripts.

Experiments:
  ocean_r3   blrsc / spire / spire_pref_embed on the Atlantic graphs
  dimacs_r3  blrsc / spire / spire_pref_embed on the DIMACS road networks
  alpha_r3   spire_given_alpha on both (one interval per graph and k,
             median +- IQR/8 of the alpha borders)

Figures comparing algorithms use, by default, only the (graph, k, sampling_id,
source, target) instances completed by every compared algorithm (see
restrict_to_common_queries); --all-queries uses every available row.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.paths import RESULTS_DIR

# Experiments

OCEAN_EXPERIMENT_ID = "ocean_r3"
DIMACS_EXPERIMENT_ID = "dimacs_r3"
OCEAN_ALPHA_EXPERIMENT_ID = "alpha_r3"
DIMACS_ALPHA_EXPERIMENT_ID = "alpha_r3"

# Graphs. graph_key: "atlantic_<res>" for ocean, the graph_family for DIMACS.

OCEAN_GRAPHS = ["atlantic_4", "atlantic_5"]

# Ascending graph size (NY 264k, BAY 321k, COL 436k, FLA 1.07M, NW 1.21M,
# NE 1.52M nodes).
DIMACS_GRAPHS = [
    "dimacs_ny",
    "dimacs_bay",
    "dimacs_col",
    "dimacs_fla",
    "dimacs_nw",
    "dimacs_ne",
]

GRAPH_LABELS: dict[str, str] = {
    "atlantic_3": "Atlantic 3",
    "atlantic_4": "Atlantic 4",
    "atlantic_5": "Atlantic 5",
    "dimacs_ny": "NY",
    "dimacs_bay": "BAY",
    "dimacs_col": "COL",
    "dimacs_fla": "FLA",
    "dimacs_nw": "NW",
    "dimacs_ne": "NE",
}

# Colorblind-safe (Okabe-Ito) colors for figures with one series per graph.
GRAPH_COLORS: dict[str, str] = {
    "atlantic_4": "#009E73",
    "atlantic_5": "#56B4E9",
    "dimacs_ny": "#E69F00",
    "dimacs_bay": "#CC79A7",
    "dimacs_col": "#000000",
    "dimacs_fla": "#882255",  # Tol wine instead of the hard-to-read Okabe-Ito yellow
    "dimacs_nw": "#0072B2",
    "dimacs_ne": "#D55E00",
}
GRAPH_MARKERS: dict[str, str] = {
    "atlantic_4": "v",
    "atlantic_5": "^",
    "dimacs_ny": "P",
    "dimacs_bay": "X",
    "dimacs_col": "*",
    "dimacs_fla": "h",
    "dimacs_nw": "d",
    "dimacs_ne": "p",
}

COUNT_FONT_SIZE = 5  # per-panel "n = ..." annotations

# Queries per graph, k and sampling: N_BUCKETS hop buckets of QUERIES_PER_BUCKET
# pairs each (the defaults of benchmarking.query_buckets.create_query_buckets).
N_BUCKETS = 7
QUERIES_PER_BUCKET = 50


def count_label(n: int, n_buckets: int, n_samplings: int) -> str | None:
    """"n=..." annotation for a panel, or None if n covers every query of its
    n_buckets buckets and n_samplings samplings."""
    if n >= QUERIES_PER_BUCKET * n_buckets * n_samplings:
        return None
    return f"n={n}"

OUTPUT_DIR = RESULTS_DIR.parents[0] / "plots" / "revision"


# Loading

def load_experiment(experiment_id: str) -> pd.DataFrame:
    """Load all non-empty CSVs of one experiment folder.

    Adds ``graph_key`` and ``total_s`` (runtime_ms in seconds; it already
    includes the embedding build) and keeps run_id 0 only. Includes the part files in parts/ (see
    benchmarking.results.part_path); duplicate queries are kept once,
    preferring the main CSV.
    """
    folder = RESULTS_DIR / experiment_id
    paths = sorted(folder.glob("*.csv")) + sorted((folder / "parts").glob("*.csv"))
    frames = [pd.read_csv(p) for p in paths]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df[df["run_id"] == 0].copy()
    key = ["algorithm", "graph_family", "resolution", "k", "sampling_id", "source", "target"]
    key += [c for c in ("alpha_lower", "alpha_upper") if c in df.columns]
    df = df.drop_duplicates(subset=key, keep="first")
    df["resolution"] = pd.to_numeric(df["resolution"], errors="coerce")
    df["graph_key"] = [
        f"{gf}_{int(res)}" if pd.notna(res) else gf
        for gf, res in zip(df["graph_family"], df["resolution"])
    ]
    df["total_s"] = df["runtime_ms"] / 1000.0  # runtime_ms includes the embedding build (base._run_search)
    return df


def load_main() -> pd.DataFrame:
    """OCEAN_EXPERIMENT_ID + DIMACS_EXPERIMENT_ID (blrsc / spire / spire_pref_embed)."""
    return _load_ocean_and_dimacs(OCEAN_EXPERIMENT_ID, DIMACS_EXPERIMENT_ID)


def load_alpha() -> pd.DataFrame:
    """OCEAN_ALPHA_EXPERIMENT_ID (Atlantic) + DIMACS_ALPHA_EXPERIMENT_ID (DIMACS)."""
    return _load_ocean_and_dimacs(OCEAN_ALPHA_EXPERIMENT_ID, DIMACS_ALPHA_EXPERIMENT_ID)


def _load_ocean_and_dimacs(ocean_id: str, dimacs_id: str) -> pd.DataFrame:
    """Non-DIMACS rows of ocean_id + DIMACS rows of dimacs_id."""
    ocean, dimacs = load_experiment(ocean_id), load_experiment(dimacs_id)
    if not ocean.empty:
        ocean = ocean[~ocean["graph_key"].isin(DIMACS_GRAPHS)]
    if not dimacs.empty:
        dimacs = dimacs[dimacs["graph_key"].isin(DIMACS_GRAPHS)]
    return pd.concat([ocean, dimacs], ignore_index=True)


def present_dimacs_graphs(df: pd.DataFrame) -> list[str]:
    """DIMACS_GRAPHS that have at least one row in df, in DIMACS_GRAPHS order."""
    present = set(df["graph_key"].unique()) if not df.empty else set()
    return [g for g in DIMACS_GRAPHS if g in present]


# Common query set

QUERY_KEY = ["graph_key", "k", "sampling_id", "source", "target"]


def restrict_to_common_queries(df: pd.DataFrame, algorithms: list[str]) -> pd.DataFrame:
    """Keep only query instances (QUERY_KEY) completed by every algorithm in `algorithms`."""
    df = df[df["algorithm"].isin(algorithms)]
    n_algos_present = df.groupby(QUERY_KEY)["algorithm"].transform("nunique")
    return df[n_algos_present == len(algorithms)]


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--all-queries", action="store_true",
        help="Use every available query instead of only those completed by "
             "all compared algorithms.",
    )
    return parser.parse_args()
