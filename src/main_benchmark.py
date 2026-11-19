"""Benchmark runner: one (algorithm, domain, graph, k, sampling) combo per
invocation, results in one CSV under data/benchmark_results/.

Resumable: queries already in the combo's CSV files are skipped, so an
interrupted task can be resubmitted (see jobscripts/generate_params.py).

Sliced: --start-index R --slice i/N runs only queries R+i, R+i+N, ... of the
combo's query list (hop buckets in increasing order) and writes them to a
separate part file (benchmarking.results.part_path), so several jobs can work
on one combo. --stop-index S ends the query list at S (exclusive).

--alpha-width selects the SPIRE-I interval (experiment_r1.ALPHA_WIDTHS); widths
other than the default write to their own experiment folders.

Run `python src/main_build_data.py` (jobscripts/build_data.sh) first so that
all graphs and queries are cached before concurrent jobs start.

Usage:
    python src/main_benchmark.py --algorithm spire --domain ocean --resolution 3 --k 5 --sampling 0
    python src/main_benchmark.py --algorithm blrsc --domain dimacs --dimacs BAY --k 10 --sampling 1
    python src/main_benchmark.py --algorithm spire_given_alpha --domain dimacs --dimacs FLA --k 2 --sampling 0
    python src/main_benchmark.py --algorithm spire --domain dimacs --dimacs NY --k 5 --sampling 0 --slice 0/2
"""
import gc
import sys
import csv
import argparse
from pathlib import Path

try:
    import resource
    def _peak_rss_kb() -> int:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
except ImportError:
    def _peak_rss_kb() -> int:
        return -1

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.blrsc import blrsc
from algorithms.spire import spire, spire_pref_embed, spire_given_alpha
from benchmarking.experiment_r1 import (
    OCEAN_GRAPH_FAMILY,
    OCEAN_RESOLUTIONS,
    DIMACS_FAMILIES,
    K_VALUES,
    ALPHA_K_VALUES,
    ALGORITHMS as ALGORITHM_NAMES,
    ALPHA_ALGORITHM,
    OCEAN_EXPERIMENT_ID,
    DIMACS_EXPERIMENT_ID,
    ALPHA_EXPERIMENT_ID,
    DIMACS_ALPHA_EXPERIMENT_ID,
    ALPHA_WIDTHS,
    DEFAULT_ALPHA_WIDTH,
    OCEAN_MIN_SPEED,
    OCEAN_MAX_SPEED,
    derive_alpha_interval,
)
from benchmarking.graph_cache import load_or_create_atlantic_graph, load_or_create_dimacs_street_graph
from benchmarking.paths import result_path_v2
from benchmarking.query_cache import load_or_create_queries_v2
from benchmarking.results import (
    ensure_results_file_v2, append_result_v2,
    ensure_results_file_alpha, append_result_alpha,
    part_path, combo_files,
)

ROOT_PATH = Path(__file__).resolve().parents[1]

ALGORITHMS = {
    "blrsc": blrsc,
    "spire": spire,
    "spire_pref_embed": spire_pref_embed,
}


def generate_speeds(k: int) -> list[float]:
    import numpy as np
    step = (OCEAN_MAX_SPEED - OCEAN_MIN_SPEED) / (k + 1.0)
    return np.arange(OCEAN_MIN_SPEED + step, OCEAN_MAX_SPEED, step)[:k].tolist()


def _done_pairs(path: Path) -> set[tuple[int, int]]:
    done = set()
    for p in combo_files(path):
        with p.open("r", newline="") as f:
            done.update((int(row["source"]), int(row["target"])) for row in csv.DictReader(f))
    return done


def _done_alpha_keys(path: Path) -> set[tuple[float, float, int, int]]:
    done = set()
    for p in combo_files(path):
        with p.open("r", newline="") as f:
            done.update(
                (round(float(row["alpha_lower"]), 9), round(float(row["alpha_upper"]), 9),
                 int(row["source"]), int(row["target"]))
                for row in csv.DictReader(f)
            )
    return done


def _queries_to_run(queries, start_index: int, stop_index: int | None, slice_index: int, n_slices: int) -> list:
    ordered = [query for bucket in queries.buckets.values() for query in bucket]
    return ordered[start_index + slice_index:stop_index:n_slices]


def _output_path(path: Path, start_index: int, stop_index: int | None, slice_index: int, n_slices: int) -> Path:
    if start_index == 0 and stop_index is None and n_slices == 1:
        return path
    return part_path(path, start_index, slice_index, n_slices, stop_index)


def run_plain(algorithm_name, graph, queries, experiment_id, graph_family, resolution, k, sampling_id,
              start_index, stop_index, slice_index, n_slices) -> None:
    path = result_path_v2(experiment_id, algorithm_name, graph_family, resolution, k, sampling_id)
    out_path = _output_path(path, start_index, stop_index, slice_index, n_slices)
    ensure_results_file_v2(out_path)

    done = _done_pairs(path)
    algorithm = ALGORITHMS[algorithm_name]
    todo = _queries_to_run(queries, start_index, stop_index, slice_index, n_slices)
    n_open = sum((q.source, q.target) not in done for q in todo)
    print(f"{out_path.name}: {len(done)} of the combo already present, {n_open}/{len(todo)} of this job to run")

    for query in todo:
        if (query.source, query.target) in done:
            continue
        done = _done_pairs(path)  # another job of this combo may have finished it since
        if (query.source, query.target) in done:
            continue
        _, stats = algorithm(query.source, query.target, graph)
        append_result_v2(
            out_path, algorithm=algorithm_name, graph_family=graph_family, resolution=resolution,
            k=k, sampling_id=sampling_id, run_id=0, query=query, stats=stats,
            peak_rss_kb=_peak_rss_kb(),
        )


def run_alpha(graph, queries, experiment_id, graph_family, resolution, k, sampling_id,
              start_index, stop_index, slice_index, n_slices, iqr_fraction) -> None:
    path = result_path_v2(experiment_id, ALPHA_ALGORITHM, graph_family, resolution, k, sampling_id)
    out_path = _output_path(path, start_index, stop_index, slice_index, n_slices)
    ensure_results_file_alpha(out_path)

    alpha = derive_alpha_interval(graph, iqr_fraction)
    key = lambda q: (round(alpha.lower, 9), round(alpha.upper, 9), q.source, q.target)
    done = _done_alpha_keys(path)
    todo = _queries_to_run(queries, start_index, stop_index, slice_index, n_slices)
    n_open = sum(key(q) not in done for q in todo)
    print(f"{out_path.name}: alpha=[{alpha.lower:.6f}, {alpha.upper:.6f}], "
          f"{len(done)} of the combo already present, {n_open}/{len(todo)} of this job to run")

    for query in todo:
        if key(query) in done:
            continue
        done = _done_alpha_keys(path)  # another job of this combo may have finished it since
        if key(query) in done:
            continue
        _, stats = spire_given_alpha(query.source, query.target, graph, alpha)
        append_result_alpha(
            out_path, algorithm=ALPHA_ALGORITHM, graph_family=graph_family, resolution=resolution,
            k=k, sampling_id=sampling_id, run_id=0, alpha=alpha, query=query, stats=stats,
            peak_rss_kb=_peak_rss_kb(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", required=True, choices=ALGORITHM_NAMES + [ALPHA_ALGORITHM])
    parser.add_argument("--domain", required=True, choices=["ocean", "dimacs"])
    parser.add_argument("--resolution", type=int, choices=OCEAN_RESOLUTIONS, help="ocean domain only")
    parser.add_argument("--dimacs", choices=list(DIMACS_FAMILIES), help="dimacs domain only")
    parser.add_argument("--k", type=int, required=True, choices=K_VALUES)
    parser.add_argument("--sampling", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0,
                        help="skip the first queries of the combo's query list (default: 0)")
    parser.add_argument("--stop-index", type=int, default=None,
                        help="end the combo's query list at this index, exclusive (default: run to the end)")
    parser.add_argument("--slice", default="0/1", metavar="i/N",
                        help="from --start-index on, run every N-th query starting with the i-th (default: 0/1)")
    parser.add_argument("--alpha-width", choices=list(ALPHA_WIDTHS), default=DEFAULT_ALPHA_WIDTH,
                        help="spire_given_alpha only: interval width, see experiment_r1.ALPHA_WIDTHS "
                             f"(default: {DEFAULT_ALPHA_WIDTH})")
    args = parser.parse_args()
    slice_index, n_slices = (int(x) for x in args.slice.split("/"))
    if not 0 <= slice_index < n_slices:
        parser.error("--slice must be i/N with 0 <= i < N.")
    if args.algorithm == ALPHA_ALGORITHM and args.k not in ALPHA_K_VALUES:
        parser.error(f"{ALPHA_ALGORITHM} runs at k in {ALPHA_K_VALUES} only (see experiment_r1.ALPHA_K_VALUES).")
    if args.alpha_width != DEFAULT_ALPHA_WIDTH and args.algorithm != ALPHA_ALGORITHM:
        parser.error("--alpha-width applies to spire_given_alpha only.")

    if args.domain == "ocean":
        if args.resolution is None:
            parser.error("--resolution is required for the ocean domain.")
        graph = load_or_create_atlantic_graph(
            root_path=ROOT_PATH, resolution=args.resolution, speeds=generate_speeds(args.k)
        )
        graph_family, resolution, experiment_id = OCEAN_GRAPH_FAMILY, args.resolution, OCEAN_EXPERIMENT_ID
        alpha_experiment_id = ALPHA_EXPERIMENT_ID
    else:
        if args.dimacs is None:
            parser.error("--dimacs is required for the dimacs domain.")
        graph_family = DIMACS_FAMILIES[args.dimacs]
        graph = load_or_create_dimacs_street_graph(family=graph_family, dimacs_name=args.dimacs, k=args.k)
        resolution, experiment_id = None, DIMACS_EXPERIMENT_ID
        alpha_experiment_id = DIMACS_ALPHA_EXPERIMENT_ID

    queries = load_or_create_queries_v2(
        graph=graph, graph_family=graph_family, resolution=resolution, k=args.k, sampling_id=args.sampling,
    )

    # Move the graph and queries (millions of long-lived objects) into the
    # permanent generation so the cyclic GC does not traverse them during the searches.
    gc.collect()
    gc.freeze()

    iqr_fraction, width_experiment_id = ALPHA_WIDTHS[args.alpha_width]
    if args.alpha_width != DEFAULT_ALPHA_WIDTH:
        alpha_experiment_id = width_experiment_id

    if args.algorithm == ALPHA_ALGORITHM:
        run_alpha(graph, queries, alpha_experiment_id, graph_family, resolution, args.k, args.sampling,
                  args.start_index, args.stop_index, slice_index, n_slices, iqr_fraction)
    else:
        run_plain(args.algorithm, graph, queries, experiment_id, graph_family, resolution, args.k, args.sampling,
                  args.start_index, args.stop_index, slice_index, n_slices)
