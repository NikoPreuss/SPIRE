"""Memory of one query of one algorithm, measured in a fresh process.

The benchmark's peak_rss_kb is the high-water mark of a whole job (many
queries in one process), so it can exceed a query's own peak. This script runs
a single query and records, besides the SearchStats:

  rss_load_kb           RSS after loading the graph and gc.freeze()
  query_peak_rss_kb     peak RSS during the query, graph included (VmHWM, reset after loading)
  children_peak_rss_kb  largest peak RSS of a forked worker (SPIRE-E builds its per-speed
                        bounds in worker processes; includes pages shared with this process)
  arenas_highwater      pymalloc arenas at their high-water mark (times arena_bytes)

Linux only (VmHWM, clear_refs); elsewhere the RSS fields are -1.

Usage (one query per process):
    python -O src/main_memory.py --algorithm spire --domain dimacs --dimacs BAY --k 20 \
        --source 123 --target 456

Jobs: jobscripts/generate_params_memory.py + jobscripts/memory.sh.
Results: data/memory/<algorithm>_<graph>_k<k>_<source>_<target>.json, summarized by
src/benchmarking/plotting/revision/table_memory.py.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT_PATH = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_PATH / "data" / "memory"
ALGORITHMS = ["blrsc", "spire", "spire_pref_embed"]


def _rss_kb(field: str) -> int:
    from main_memory_probe import _proc_status_kb
    return _proc_status_kb(field) if Path("/proc/self/status").exists() else -1


def _reset_peak_rss() -> None:
    from main_memory_probe import _reset_peak_rss as reset
    if Path("/proc/self/clear_refs").exists():
        reset()


def result_path(out_dir: Path, algorithm: str, graph: str, k: int, source: int, target: int) -> Path:
    return out_dir / f"{algorithm}_{graph}_k{k}_{source}_{target}.json"


def run(args) -> None:
    from benchmarking.experiment_r1 import DIMACS_FAMILIES, OCEAN_GRAPH_FAMILY
    from benchmarking.graph_cache import load_or_create_atlantic_graph, load_or_create_dimacs_street_graph
    from main_benchmark import generate_speeds
    from main_memory_probe import _malloc_arenas
    from src.algorithms.blrsc import blrsc
    from src.algorithms.spire import spire, spire_pref_embed

    graph_name = f"{OCEAN_GRAPH_FAMILY}_res{args.resolution}" if args.domain == "ocean" else DIMACS_FAMILIES[args.dimacs]
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR
    out = result_path(out_dir, args.algorithm, graph_name, args.k, args.source, args.target)
    if out.exists():
        print(f"{out.name} exists, skipping")
        return

    if args.domain == "ocean":
        graph = load_or_create_atlantic_graph(root_path=ROOT_PATH, resolution=args.resolution,
                                              speeds=generate_speeds(args.k))
    else:
        graph = load_or_create_dimacs_street_graph(family=graph_name, dimacs_name=args.dimacs, k=args.k)

    # same as main_benchmark.py
    gc.collect()
    gc.freeze()

    rss_load_kb = _rss_kb("VmRSS")
    _reset_peak_rss()

    algorithm = {"blrsc": blrsc, "spire": spire, "spire_pref_embed": spire_pref_embed}[args.algorithm]
    skyline, stats = algorithm(args.source, args.target, graph)

    query_peak_rss_kb = _rss_kb("VmHWM")
    children_peak_rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss if resource else -1
    arenas_highwater, arena_bytes = _malloc_arenas()

    row = dict(
        algorithm=args.algorithm, graph=graph_name, k=args.k, source=args.source, target=args.target,
        runtime_ms=stats.runtime_ms, embedding_build_ms=stats.embedding_build_ms,
        rss_load_kb=rss_load_kb, query_peak_rss_kb=query_peak_rss_kb, children_peak_rss_kb=children_peak_rss_kb,
        arenas_highwater=arenas_highwater, arena_bytes=arena_bytes,
        generated_labels=stats.generated_labels, queue_pushes=stats.queue_pushes, queue_pops=stats.queue_pops,
        dominance_checks=stats.dominance_checks, nodes_visited=stats.nodes_visited, skyline_size=stats.skyline_size,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row) + "\n", encoding="utf-8")
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--domain", choices=["ocean", "dimacs"], required=True)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--dimacs")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--out-dir", help=f"result directory (default {OUT_DIR})")
    run(parser.parse_args())
