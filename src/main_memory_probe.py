"""Memory probe for a single query of a single algorithm.

The peak_rss_kb column of the benchmark is the process high-water mark,
including the graph and all earlier queries of the job. This script runs one
query in a fresh process and records, besides the SearchStats:

  rss_load_kb        RSS after loading the graph and gc.freeze()
  query_peak_rss_kb  peak RSS during the query (VmHWM, reset after loading)
  traced_peak_bytes  --tracemalloc only: peak of Python allocations during the query
  arenas_highwater   pymalloc arenas at their high-water mark (times arena_bytes)
  max_stored_labels  largest number of labels in all node skylines (sampled)
  max_heap_entries   largest heap length of the priority queue
  max_batch          largest number of labels created by one node expansion

The probes are wrappers installed at runtime; the algorithms are unchanged.

Usage (Linux, one query per process):
    python -O src/main_memory_probe.py --algorithm blrsc --domain ocean --resolution 5 --k 20 \
        --source 123 --target 456 [--tracemalloc]
    python src/main_memory_probe.py --summarize

Results: data/memory_probe/<algorithm>_<graph>_k<k>_<source>_<target>_<mode>.json
"""
import argparse
import gc
import json
import os
import re
import sys
import tempfile
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT_PATH = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT_PATH / "data" / "memory_probe"
SAMPLE_EVERY = 2000  # expansions between two stored-label counts


def _proc_status_kb(field: str) -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return -1


def _reset_peak_rss() -> None:
    # "5" resets the peak RSS (VmHWM) of the process to its current RSS (Linux >= 4.0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def _malloc_arenas() -> tuple[int, int]:
    """(arenas at the high-water mark, bytes per arena) from sys._debugmallocstats().

    That function writes to the C-level stderr, so fd 2 is redirected to a file."""
    with tempfile.TemporaryFile(mode="w+") as tmp:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(tmp.fileno(), 2)
        try:
            sys._debugmallocstats()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read()
    highwater = int(re.search(r"# arenas highwater mark\s*=\s*([\d,]+)", text).group(1).replace(",", ""))
    arena_bytes = int(re.search(r"arenas \* ([\d,]+) bytes/arena", text).group(1).replace(",", ""))
    return highwater, arena_bytes


def _install_probes(probe: dict) -> dict:
    """Wrap the priority queue, the search state and the expansion functions."""
    import src.algorithms.base as base
    import src.algorithms.blrsc as blrsc_mod
    import src.algorithms.spire as spire_mod

    class ProbedQueue(base.UniquePriorityQueue):
        def put(self, item):
            super().put(item)
            if len(self.heap) > probe["max_heap_entries"]:
                probe["max_heap_entries"] = len(self.heap)

    class ProbedState(base.SearchState):
        __slots__ = ()

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            probe["state"] = self

    def stored_labels() -> int:
        return sum(len(s) for s in probe["state"].path_skyline_at_node)

    def wrap(expand):
        def probed(state, node):
            out = expand(state, node)
            probe["max_batch"] = max(probe["max_batch"], len(out))
            probe["expansions"] += 1
            if probe["expansions"] % SAMPLE_EVERY == 0:
                probe["max_stored_labels"] = max(probe["max_stored_labels"], stored_labels())
            return out
        return probed

    base.UniquePriorityQueue = ProbedQueue
    base.SearchState = ProbedState
    blrsc_mod.expand_basic = wrap(blrsc_mod.expand_basic)
    spire_mod.expand_advanced = wrap(spire_mod.expand_advanced)
    probe["stored_labels"] = stored_labels
    return {"blrsc": blrsc_mod.blrsc, "spire": spire_mod.spire, "spire_pref_embed": spire_mod.spire_pref_embed}


def run(args) -> None:
    from benchmarking.experiment_r1 import DIMACS_FAMILIES, OCEAN_GRAPH_FAMILY
    from benchmarking.graph_cache import load_or_create_atlantic_graph, load_or_create_dimacs_street_graph
    from main_benchmark import generate_speeds

    probe = {"max_heap_entries": 0, "max_batch": 0, "expansions": 0, "max_stored_labels": 0}
    algorithms = _install_probes(probe)

    if args.domain == "ocean":
        graph_name = f"{OCEAN_GRAPH_FAMILY}_res{args.resolution}"
        graph = load_or_create_atlantic_graph(root_path=ROOT_PATH, resolution=args.resolution,
                                              speeds=generate_speeds(args.k))
    else:
        graph_name = DIMACS_FAMILIES[args.dimacs]
        graph = load_or_create_dimacs_street_graph(family=graph_name, dimacs_name=args.dimacs, k=args.k)

    # same as main_benchmark.py
    gc.collect()
    gc.freeze()

    mode = "trace" if args.tracemalloc else "rss"
    rss_load_kb = _proc_status_kb("VmRSS")
    _reset_peak_rss()
    if args.tracemalloc:
        tracemalloc.start()

    _, stats = algorithms[args.algorithm](args.source, args.target, graph)

    traced_peak = tracemalloc.get_traced_memory()[1] if args.tracemalloc else None
    if args.tracemalloc:
        tracemalloc.stop()
    query_peak_rss_kb = _proc_status_kb("VmHWM")
    probe["max_stored_labels"] = max(probe["max_stored_labels"], probe["stored_labels"]())
    arenas_highwater, arena_bytes = _malloc_arenas()

    row = dict(
        algorithm=args.algorithm, graph=graph_name, k=args.k, source=args.source, target=args.target, mode=mode,
        n_nodes=graph.n_nodes, rss_load_kb=rss_load_kb, query_peak_rss_kb=query_peak_rss_kb,
        traced_peak_bytes=traced_peak, arenas_highwater=arenas_highwater, arena_bytes=arena_bytes,
        max_stored_labels=probe["max_stored_labels"], max_heap_entries=probe["max_heap_entries"],
        max_batch=probe["max_batch"], expansions=probe["expansions"],
        runtime_ms=stats.runtime_ms, generated_labels=stats.generated_labels, queue_pushes=stats.queue_pushes,
        queue_pops=stats.queue_pops, nodes_visited=stats.nodes_visited, skyline_size=stats.skyline_size,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.algorithm}_{graph_name}_k{args.k}_{args.source}_{args.target}_{mode}.json"
    out.write_text(json.dumps(row) + "\n", encoding="utf-8")
    print(json.dumps(row, indent=1))


def summarize() -> None:
    import pandas as pd

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("*.json"))]
    if not rows:
        print(f"no results in {OUT_DIR}")
        return
    df = pd.DataFrame(rows)
    gb = 1e9
    df["load_GB"] = df.rss_load_kb * 1024 / gb
    df["query_GB"] = (df.query_peak_rss_kb - df.rss_load_kb) * 1024 / gb
    df["arenas_GB"] = df.arenas_highwater * df.arena_bytes / gb
    df["traced_GB"] = df.traced_peak_bytes / gb
    df["runtime_s"] = df.runtime_ms / 1000
    key = ["graph", "k", "source", "target", "algorithm"]
    rss = df[df["mode"] == "rss"].set_index(key)
    trace = df[df["mode"] == "trace"].set_index(key)[["traced_GB"]]
    table = rss[["load_GB", "query_GB", "arenas_GB", "max_stored_labels", "max_heap_entries", "max_batch",
                 "generated_labels", "runtime_s"]].join(trace, how="outer")
    pd.set_option("display.width", 250)
    print(table.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summarize", action="store_true", help="print a table of all probe results and exit")
    parser.add_argument("--algorithm", choices=["blrsc", "spire", "spire_pref_embed"])
    parser.add_argument("--domain", choices=["ocean", "dimacs"])
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--dimacs")
    parser.add_argument("--k", type=int)
    parser.add_argument("--source", type=int)
    parser.add_argument("--target", type=int)
    parser.add_argument("--tracemalloc", action="store_true",
                        help="trace Python allocations (peak memory in use); slower, RSS not comparable")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        if None in (args.algorithm, args.domain, args.k, args.source, args.target):
            parser.error("--algorithm, --domain, --k, --source and --target are required.")
        run(args)
