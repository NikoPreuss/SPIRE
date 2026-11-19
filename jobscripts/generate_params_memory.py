"""Generate the params files of jobscripts/memory.sh: the memory table
(src/benchmarking/plotting/revision/table_memory.py).

Per row of the table (table_memory.ROWS) and algorithm (BLRSC, SPIRE) all
benchmark queries, each in its own process through
src/main_memory.py, results in data/memory/. One query per process, since the
benchmark's peak_rss_kb is the high-water mark of a whole job (many queries in
one process), which can exceed a query's own peak.

One params line = one array task = several queries of one (row, algorithm),
separated by ";", run one after another. Queries are packed in benchmark order
up to TASK_HOURS of benchmark runtime per task; a longer query is a task of its
own. Queries with a result in data/memory/ are left out, so a rerun emits only
what is missing.

Memory request: the largest benchmark peak_rss_kb of the (row, algorithm) x
MEM_FACTOR x --mem-scale, rounded up to MEM_STEP_GB. One params file per memory
request, since --mem holds for a whole array; --mem-scale scales all requests.

Run from the project root, then submit the printed sbatch commands:
    python jobscripts/generate_params_memory.py [--mem-scale X] [--only GRAPH_KEY:K ...]
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarking.paths import result_path_v2
from benchmarking.plotting.revision.common import DIMACS_EXPERIMENT_ID, OCEAN_EXPERIMENT_ID
from benchmarking.plotting.revision.table_memory import ALGORITHMS, NETWORKS, ROWS, SAMPLING
from benchmarking.results import combo_files

HERE = Path(__file__).parent

TASK_HOURS = 24.0
MEM_FACTOR = 1.3
MEM_STEP_GB = 8
RESULT_DIR = HERE.parent / "data" / "memory"
PREFIX = "params_memory_"

GRAPH_ARGS = {
    "atlantic_4": "--domain ocean --resolution 4",
    "atlantic_5": "--domain ocean --resolution 5",
    "dimacs_ny": "--domain dimacs --dimacs NY",
    "dimacs_bay": "--domain dimacs --dimacs BAY",
    "dimacs_col": "--domain dimacs --dimacs COL",
    "dimacs_nw": "--domain dimacs --dimacs NW",
}


def graph_name(graph_key: str) -> str:
    family, resolution, _ = NETWORKS[graph_key]
    return f"{family}_res{resolution}" if family == "atlantic" else family


def _benchmark_queries(graph_key: str, algorithm: str, k: int) -> pd.DataFrame:
    family, resolution, _ = NETWORKS[graph_key]
    experiment_id = OCEAN_EXPERIMENT_ID if family == "atlantic" else DIMACS_EXPERIMENT_ID
    frames = [pd.read_csv(p) for p in combo_files(result_path_v2(experiment_id, algorithm, family, resolution, k, SAMPLING))]
    rows = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    return rows.drop_duplicates(["source", "target"])


def _done(algorithm: str, graph_key: str, k: int, source: int, target: int) -> bool:
    return (RESULT_DIR / f"{algorithm}_{graph_name(graph_key)}_k{k}_{source}_{target}.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mem-scale", type=float, default=1.0,
                        help="multiply all memory requests")
    parser.add_argument("--only", nargs="+", metavar="GRAPH_KEY:K",
                        help="only these table rows, e.g. dimacs_nw:2 dimacs_nw:5")
    parser.add_argument("--tag", default="",
                        help="params files params_memory_<tag>_<M>G.txt; only files with the same "
                             "tag are replaced, so params files of running arrays stay untouched")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=ALGORITHMS,
                        help="only these algorithms")
    parser.add_argument("--hardest-first", action="store_true",
                        help="pack the queries in order of decreasing benchmark peak, so the likely "
                             "largest query runs first instead of near the end")
    args = parser.parse_args()
    rows = ROWS
    if args.only:
        wanted = {(g, int(k)) for g, k in (s.split(":") for s in args.only)}
        assert wanted <= set(ROWS), f"not in table_memory.ROWS: {wanted - set(ROWS)}"
        rows = [r for r in ROWS if r in wanted]
    prefix = f"{PREFIX}{args.tag}_" if args.tag else PREFIX

    files = {}           # mem_gb -> list of task lines
    total_h, longest_h = 0.0, 0.0
    for graph_key, k in rows:
        for algorithm in args.algorithms:
            queries = _benchmark_queries(graph_key, algorithm, k)
            if args.hardest_first:
                queries = queries.sort_values("peak_rss_kb", ascending=False, kind="stable")
            peak_gb = queries["peak_rss_kb"].max() * 1024 / 2**30
            mem_gb = MEM_STEP_GB * math.ceil(peak_gb * MEM_FACTOR * args.mem_scale / MEM_STEP_GB)
            n_all = len(queries)
            queries = queries[[not _done(algorithm, graph_key, k, q.source, q.target) for q in queries.itertuples()]]
            if queries.empty:
                print(f"{graph_key} k={k} {algorithm}: all {n_all} queries done")
                continue

            tasks, current, current_h = [], [], 0.0
            for q in queries.itertuples():
                hours = q.runtime_ms / 3.6e6
                if current and current_h + hours > TASK_HOURS:
                    tasks.append(current)
                    current, current_h = [], 0.0
                current.append(f"--algorithm {algorithm} {GRAPH_ARGS[graph_key]} --k {k} "
                               f"--source {q.source} --target {q.target}")
                current_h += hours
                total_h += hours
                longest_h = max(longest_h, hours)
            tasks.append(current)

            files.setdefault(mem_gb, []).extend(" ; ".join(t) for t in tasks)
            print(f"{graph_key} k={k} {algorithm}: {len(queries)} of {n_all} queries, {len(tasks)} tasks, "
                  f"benchmark peak {peak_gb:.1f} GiB -> --mem={mem_gb}G")

    print(f"\nbenchmark runtime of all queries {total_h:.0f} h, longest query {longest_h:.1f} h\n")
    for old in HERE.glob(f"{prefix}*G.txt"):
        if old.name[len(prefix):-len("G.txt")].isdigit():  # untagged run: leave tagged files alone
            old.unlink()
    for mem_gb, lines in sorted(files.items()):
        out = HERE / f"{prefix}{mem_gb}G.txt"
        out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        print(f"sbatch --mem={mem_gb}G --array=0-{len(lines) - 1} jobscripts/memory.sh jobscripts/{out.name}")


if __name__ == "__main__":
    main()
