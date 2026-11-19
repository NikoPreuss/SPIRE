"""Per-phase runtime breakdown of spire and spire_pref_embed (SPIRE-E) queries.

Runs algorithms.spire.spire / spire_pref_embed on the benchmark graphs and
queries, one (algorithm, graph, k) combo per invocation as in main_benchmark.py,
and appends one row per query to
data/benchmark_results/profile_r3/<algorithm>_<graph_family>_res<r>_k<k>_s<s>.csv
(sliced runs: parts/). Summarize with
src/benchmarking/plotting/revision/table_profile_breakdown.py.

cProfile is not used because its per-call overhead distorts cheap, frequent
calls. Instead the functions below are wrapped in perf_counter_ns timers at
their module-level call sites. Each phase gets its exclusive time (a nested
timed call is charged to the inner phase only):

  embed_phase1   create_query_embedding up to the end of the two bounded
                 searches (the whole embedding for spire)
  embed_phase2   spire_pref_embed only: the remaining 2k-2 per-speed searches
  seeding        spire_pref_embed only: inserting the backward-search routes
                 into the target skyline
  lb_vector      per-node lower bound from the embedding (also the queue key)
  lb_per_speed   spire_pref_embed: per-node per-speed lower bounds
  hull_build     spire_pref_embed: per-node lower-left hull of those bounds
                 and its alpha intervals
  hull_match     spire_pref_embed: per-path hull entry matching (_lb_for_path_pref)
  prune          forward pruning against the target skyline
  edge_alpha     per-node alpha intervals of the outgoing edges
  expansion      expansion merge (path x edge alpha intervals), label creation
  insertion      skyline insertion: dominance test, removal of dominated labels
  alpha_update   alpha interval maintenance of the node skyline on an insert
  other          residual of runtime_ms: queue operations, loop overhead

Part of the timer overhead falls outside every timed interval and would be
counted as other. Therefore, unless --no-baseline is given, each query is first
run without timers and its runtime stored as baseline_runtime_ms; the summary
uses other = baseline - phases. CPU time (including pool workers) and cyclic
GC time are recorded for the instrumented run.

On Windows the embedding pool falls back to serial searches, which are still
counted as embed_phase2.

Usage (same graph/k/sampling arguments as main_benchmark.py):
    python -O src/profile_breakdown.py --algorithm spire_pref_embed --domain ocean --resolution 4 --k 20 --sampling 0
    python -O src/profile_breakdown.py --algorithm spire --domain dimacs --dimacs NY --k 2 --sampling 0 --start-index 150 --stop-index 200
"""
import argparse
import csv
import gc
import os
import sys
from pathlib import Path
from time import perf_counter_ns

ROOT_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_PATH))
sys.path.insert(0, str(ROOT_PATH / "src"))

import src.algorithms.base as base_mod
import src.algorithms.spire as spire_mod
import src.data_structures.embedding as embedding_mod
import src.objectives.dominance as dominance_mod
from src.benchmarking.experiment_r1 import OCEAN_GRAPH_FAMILY, OCEAN_RESOLUTIONS, DIMACS_FAMILIES, K_VALUES
from src.benchmarking.graph_cache import load_or_create_atlantic_graph, load_or_create_dimacs_street_graph
from src.benchmarking.paths import result_path_v2
from src.benchmarking.query_cache import load_or_create_queries_v2
from src.benchmarking.results import combo_files
from src.main_benchmark import generate_speeds, _queries_to_run, _output_path

PROFILE_EXPERIMENT_ID = "profile_r3"

ALGORITHMS = {
    "spire": spire_mod.spire,
    "spire_pref_embed": spire_mod.spire_pref_embed,
}

PHASES = [
    "embed_phase1", "embed_phase2", "seeding",
    "lb_vector", "lb_per_speed", "hull_build", "hull_match", "prune",
    "edge_alpha", "expansion", "insertion", "alpha_update",
]

STATS_FIELDS = [
    "runtime_ms", "embedding_build_ms", "generated_labels", "seeded_labels", "nodes_visited",
    "dominance_checks", "queue_pushes", "queue_pops", "skyline_size",
]

HEADER = (
    ["algorithm", "graph_family", "resolution", "k", "sampling_id", "run_id", "bucket_target", "actual_hops",
     "source", "target", "baseline_runtime_ms"]
    + STATS_FIELDS
    + ["cpu_ms", "children_cpu_ms", "gc_ms", "gc_collections"]
    + [f"{p}_ms" for p in PHASES] + ["other_ms"]
    + [f"{p}_calls" for p in PHASES]
)


class PhaseTimer:
    """Exclusive time per phase: a timed call nested in another timed call is
    subtracted from the outer phase (child[-1] collects the inner elapsed time)."""

    def __init__(self):
        self.ns = dict.fromkeys(PHASES, 0)
        self.calls = dict.fromkeys(PHASES, 0)
        self.child = [0]

    def wrap(self, fn, key):
        ns, calls, child, clock = self.ns, self.calls, self.child, perf_counter_ns

        # no try/finally: an exception aborts the query anyway, and this runs once per label
        def timed(*args):
            child.append(0)
            t0 = clock()
            result = fn(*args)
            elapsed = clock() - t0
            ns[key] += elapsed - child.pop()
            calls[key] += 1
            child[-1] += elapsed
            return result

        return timed

    def wrap_embedding(self, fn):
        """create_query_embedding, split at its get_context() call (start of
        phase 2, pref_based only) into embed_phase1 / embed_phase2."""
        ns, calls, child, clock = self.ns, self.calls, self.child, perf_counter_ns
        original_get_context = embedding_mod.get_context
        phase2_start = []

        def marking_get_context(*args, **kwargs):
            phase2_start.append(clock())
            return original_get_context(*args, **kwargs)

        def timed(*args, **kwargs):
            phase2_start.clear()
            embedding_mod.get_context = marking_get_context
            t0 = clock()
            try:
                return fn(*args, **kwargs)
            finally:
                t1 = clock()
                embedding_mod.get_context = original_get_context
                split = phase2_start[0] if phase2_start else t1
                ns["embed_phase1"] += split - t0
                ns["embed_phase2"] += t1 - split
                calls["embed_phase1"] += 1
                calls["embed_phase2"] += bool(phase2_start)
                child[-1] += t1 - t0

        return timed


# (module, attribute, phase); each is looked up through the module at call time
_TIMED_SITES = [
    (base_mod, "calculate_network_distance_estimations", "lb_vector"),
    (base_mod, "calculate_pref_network_distance_estimations", "lb_per_speed"),
    (spire_mod, "_pareto_filter_lb_vectors", "hull_build"),
    (spire_mod, "_lb_for_path_pref", "hull_match"),
    (base_mod, "forward_estimation_pruning", "prune"),
    (spire_mod, "forward_estimation_pruning_pref", "prune"),
    (spire_mod, "ensure_edge_prefs", "edge_alpha"),
    (spire_mod, "expand_with_pref", "expansion"),
    (base_mod, "skyline_insert", "insertion"),
    (dominance_mod, "update_alpha_ranges", "alpha_update"),
]


class Instrumented:
    """Context manager: install the timers of a fresh PhaseTimer, restore the originals on exit."""

    def __init__(self):
        self.timer = PhaseTimer()
        self._originals = []

    def __enter__(self):
        timer = self.timer
        seed, insert_original = base_mod._seed_target_skyline, base_mod.skyline_insert

        # seeding is charged as a whole: its inserts must not count as search insertions
        def seed_untimed_inserts(*args, **kwargs):
            insert_timed = base_mod.skyline_insert
            base_mod.skyline_insert = insert_original
            try:
                return seed(*args, **kwargs)
            finally:
                base_mod.skyline_insert = insert_timed

        self._patch(base_mod, "create_query_embedding", timer.wrap_embedding(base_mod.create_query_embedding))
        self._patch(base_mod, "_seed_target_skyline", timer.wrap(seed_untimed_inserts, "seeding"))
        for module, name, key in _TIMED_SITES:
            self._patch(module, name, timer.wrap(getattr(module, name), key))
        return timer

    def _patch(self, module, name, replacement):
        self._originals.append((module, name, getattr(module, name)))
        setattr(module, name, replacement)

    def __exit__(self, *exc):
        for module, name, original in reversed(self._originals):
            setattr(module, name, original)
        return False


class GcTimer:
    def __init__(self):
        self.ns = 0
        self.collections = 0
        self._t0 = 0

    def __call__(self, phase, info):
        if phase == "start":
            self._t0 = perf_counter_ns()
        else:
            self.ns += perf_counter_ns() - self._t0
            self.collections += 1


def profile_query(algorithm, query, graph):
    """One instrumented run of query -> (stats, timer, cpu_ms, children_cpu_ms, gc_timer)."""
    gc_timer = GcTimer()
    gc.callbacks.append(gc_timer)
    t0 = os.times()
    try:
        with Instrumented() as timer:
            _, stats = algorithm(query.source, query.target, graph)
    finally:
        t1 = os.times()
        gc.callbacks.remove(gc_timer)
    cpu_ms = 1000.0 * ((t1.user - t0.user) + (t1.system - t0.system))
    children_cpu_ms = 1000.0 * ((t1.children_user - t0.children_user) + (t1.children_system - t0.children_system))
    return stats, timer, cpu_ms, children_cpu_ms, gc_timer


def _done_pairs(path: Path) -> set[tuple[int, int]]:
    done = set()
    for p in combo_files(path):
        with p.open("r", newline="") as f:
            done.update((int(row["source"]), int(row["target"])) for row in csv.DictReader(f))
    return done


def _ensure_header(path: Path) -> None:
    if not path.exists():
        with path.open("w", newline="") as f:
            csv.writer(f).writerow(HEADER)
        return
    with path.open("r", newline="") as f:
        existing = next(csv.reader(f), None)
    if existing != HEADER:
        raise ValueError(f"{path} has a different header than this script writes; move it away first.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", required=True, choices=list(ALGORITHMS))
    parser.add_argument("--domain", required=True, choices=["ocean", "dimacs"])
    parser.add_argument("--resolution", type=int, choices=OCEAN_RESOLUTIONS, help="ocean domain only")
    parser.add_argument("--dimacs", choices=list(DIMACS_FAMILIES), help="dimacs domain only")
    parser.add_argument("--k", type=int, required=True, choices=K_VALUES)
    parser.add_argument("--sampling", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int, default=None)
    parser.add_argument("--slice", default="0/1", metavar="i/N")
    parser.add_argument("--no-baseline", action="store_true",
                        help="skip the uninstrumented run before each instrumented one")
    parser.add_argument("--experiment-id", default=PROFILE_EXPERIMENT_ID,
                        help=f"output folder under data/benchmark_results (default: {PROFILE_EXPERIMENT_ID})")
    args = parser.parse_args()
    slice_index, n_slices = (int(x) for x in args.slice.split("/"))
    if not 0 <= slice_index < n_slices:
        parser.error("--slice must be i/N with 0 <= i < N.")

    if args.domain == "ocean":
        if args.resolution is None:
            parser.error("--resolution is required for the ocean domain.")
        graph = load_or_create_atlantic_graph(root_path=ROOT_PATH, resolution=args.resolution,
                                              speeds=generate_speeds(args.k))
        graph_family, resolution = OCEAN_GRAPH_FAMILY, args.resolution
    else:
        if args.dimacs is None:
            parser.error("--dimacs is required for the dimacs domain.")
        graph_family = DIMACS_FAMILIES[args.dimacs]
        graph = load_or_create_dimacs_street_graph(family=graph_family, dimacs_name=args.dimacs, k=args.k)
        resolution = None

    queries = load_or_create_queries_v2(graph=graph, graph_family=graph_family, resolution=resolution,
                                        k=args.k, sampling_id=args.sampling)

    # as in main_benchmark
    gc.collect()
    gc.freeze()

    path = result_path_v2(args.experiment_id, args.algorithm, graph_family, resolution, args.k, args.sampling)
    out_path = _output_path(path, args.start_index, args.stop_index, slice_index, n_slices)
    _ensure_header(out_path)

    algorithm = ALGORITHMS[args.algorithm]
    todo = _queries_to_run(queries, args.start_index, args.stop_index, slice_index, n_slices)
    done = _done_pairs(path)
    print(f"{out_path.name}: {sum((q.source, q.target) not in done for q in todo)}/{len(todo)} queries to run")

    for query in todo:
        if (query.source, query.target) in _done_pairs(path):
            continue

        baseline_ms = ""
        if not args.no_baseline:
            _, baseline_stats = algorithm(query.source, query.target, graph)
            baseline_ms = baseline_stats.runtime_ms

        stats, timer, cpu_ms, children_cpu_ms, gc_timer = profile_query(algorithm, query, graph)
        phase_ms = [timer.ns[p] / 1e6 for p in PHASES]
        other_ms = stats.runtime_ms - sum(phase_ms)

        with out_path.open("a", newline="") as f:
            csv.writer(f).writerow(
                [args.algorithm, graph_family, resolution, args.k, args.sampling, 0, query.bucket_target,
                 query.hop_distance, query.source, query.target, baseline_ms]
                + [getattr(stats, field) for field in STATS_FIELDS]
                + [cpu_ms, children_cpu_ms, gc_timer.ns / 1e6, gc_timer.collections]
                + phase_ms + [other_ms]
                + [timer.calls[p] for p in PHASES]
            )
        print(f"  {query.source}->{query.target} hops={query.hop_distance}: {stats.runtime_ms:.0f} ms "
              f"(baseline {baseline_ms if baseline_ms == '' else f'{baseline_ms:.0f}'} ms), "
              f"insertion {timer.ns['insertion'] / 1e6:.0f}, expansion {timer.ns['expansion'] / 1e6:.0f}, "
              f"hull_match {timer.ns['hull_match'] / 1e6:.0f}, other {other_ms:.0f}", flush=True)


if __name__ == "__main__":
    main()
