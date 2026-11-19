"""Generate the params files of the benchmark array jobs (jobscripts/array_job.sh).

Only combos with queries missing from their result CSVs (main CSV and part
files, see benchmarking.results.combo_files) are emitted, so rerunning this
script after interrupted jobs continues the benchmark. Output, split by CPU
count (spire_pref_embed builds its embedding in a process pool):
    params<suffix>_spire_e.txt   spire_pref_embed      (sbatch --cpus-per-task=4)
    params<suffix>_1cpu.txt      all other algorithms  (sbatch --cpus-per-task=1)

With --running and --project-hours, the remaining queries of combos that are
already being run are split into interleaved slices (see main_benchmark.py
--slice) of about --slice-days each, starting after the queries the running
jobs are expected to reach.

Run from the project root:
    python jobscripts/generate_params.py
    python jobscripts/generate_params.py --suffix _b --running jobscripts/running.txt --project-hours 24
"""
import sys
import csv
import math
import argparse
from pathlib import Path

# project root for `from src.X import Y`, src/ for `from X import Y`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarking.experiment_r1 import (
    OCEAN_GRAPH_FAMILY,
    OCEAN_RESOLUTIONS,
    DIMACS_FAMILIES,
    K_VALUES,
    ALPHA_K_VALUES,
    ALGORITHMS,
    ALPHA_ALGORITHM,
    OCEAN_EXPERIMENT_ID,
    DIMACS_EXPERIMENT_ID,
    ALPHA_EXPERIMENT_ID,
    DIMACS_ALPHA_EXPERIMENT_ID,
)
from benchmarking.experiment import SAMPLING_IDS
from benchmarking.paths import result_path_v2
from benchmarking.results import combo_files

HERE = Path(__file__).parent
N_QUERIES = 350
MULTI_CPU_ALGORITHM = "spire_pref_embed"
MIN_BUCKET_ROWS = 5  # fewer finished queries in the current bucket: average over the previous one too


def _combos(samplings: list[int]):
    """(algorithm, main result path, params line) of every combo, in params-file order."""
    for res in OCEAN_RESOLUTIONS:
        for k in K_VALUES:
            for sid in samplings:
                for algo in ALGORITHMS:
                    yield (algo, result_path_v2(OCEAN_EXPERIMENT_ID, algo, OCEAN_GRAPH_FAMILY, res, k, sid),
                           f"--algorithm {algo} --domain ocean --resolution {res} --k {k} --sampling {sid}")
                if k not in ALPHA_K_VALUES:
                    continue
                yield (ALPHA_ALGORITHM,
                       result_path_v2(ALPHA_EXPERIMENT_ID, ALPHA_ALGORITHM, OCEAN_GRAPH_FAMILY, res, k, sid),
                       f"--algorithm {ALPHA_ALGORITHM} --domain ocean --resolution {res} --k {k} --sampling {sid}")

    for name, family in DIMACS_FAMILIES.items():
        for k in K_VALUES:
            for sid in samplings:
                for algo in ALGORITHMS:
                    yield (algo, result_path_v2(DIMACS_EXPERIMENT_ID, algo, family, None, k, sid),
                           f"--algorithm {algo} --domain dimacs --dimacs {name} --k {k} --sampling {sid}")
                if k not in ALPHA_K_VALUES:
                    continue
                yield (ALPHA_ALGORITHM,
                       result_path_v2(DIMACS_ALPHA_EXPERIMENT_ID, ALPHA_ALGORITHM, family, None, k, sid),
                       f"--algorithm {ALPHA_ALGORITHM} --domain dimacs --dimacs {name} --k {k} --sampling {sid}")


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _done_count(path: Path) -> int:
    """Distinct (source, target) pairs over the combo's main and part files."""
    return len({(row["source"], row["target"]) for p in combo_files(path) for row in _read_rows(p)})


def _forward_progress(path: Path) -> tuple[int, float | None]:
    """(rows in the main CSV, average hours per query in its current bucket).

    The main CSV is written in query order, so its row count is the position
    of the job writing it.
    """
    rows = _read_rows(path) if path.exists() else []
    if not rows:
        return 0, None
    buckets = sorted({int(row["bucket_target"]) for row in rows})
    recent = [row for row in rows if int(row["bucket_target"]) == buckets[-1]]
    if len(recent) < MIN_BUCKET_ROWS and len(buckets) > 1:
        recent = [row for row in rows if int(row["bucket_target"]) in buckets[-2:]]
    hours = sum(float(row["runtime_ms"]) + float(row["embedding_build_ms"] or 0) for row in recent) / 3.6e6
    return len(rows), hours / len(recent)


def _sliced_lines(line: str, path: Path, running: bool, project_hours: float,
                  slowdown: float, slice_days: float) -> list[str]:
    position, hours_per_query = _forward_progress(path)
    if hours_per_query is None:
        start, n_slices = position, 1
    else:
        start = position + (int(project_hours / hours_per_query) if running else 0)
        work_hours = (N_QUERIES - start) * hours_per_query * slowdown
        n_slices = max(1, math.ceil(work_hours / (slice_days * 24)))
    if start >= N_QUERIES:
        return []
    return [f"{line} --start-index {start} --slice {i}/{n_slices}" for i in range(n_slices)]


def generate(suffix: str = "", samplings: list[int] = SAMPLING_IDS, running_file: Path | None = None,
             project_hours: float = 0.0, slowdown: float = 2.0, slice_days: float = 4.0) -> None:
    running = set()
    if running_file is not None:
        running = {l.strip() for l in running_file.read_text(encoding="utf-8").splitlines() if l.strip()}

    lines: dict[bool, list[str]] = {True: [], False: []}  # multi-CPU algorithm? -> lines
    n_skipped_done = n_skipped_projected = 0

    for algo, path, line in _combos(samplings):
        if _done_count(path) >= N_QUERIES:
            n_skipped_done += 1
            continue
        if running_file is None:
            new = [line]
        else:
            new = _sliced_lines(line, path, line in running, project_hours, slowdown, slice_days)
            n_skipped_projected += not new
        lines[algo == MULTI_CPU_ALGORITHM].extend(new)

    for multi_cpu, name in ((True, "spire_e"), (False, "1cpu")):
        out = HERE / f"params{suffix}_{name}.txt"
        out.write_text("".join(l + "\n" for l in lines[multi_cpu]), encoding="utf-8")
        print(f"{len(lines[multi_cpu])} jobs -> {out.name}  (array 0-{len(lines[multi_cpu]) - 1}, "
              f"--cpus-per-task={4 if multi_cpu else 1})")
    print(f"{n_skipped_done} combos already complete (skipped), samplings {samplings}")
    if running_file is not None:
        print(f"{n_skipped_projected} combos expected to be finished by their running job (skipped)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suffix", default="",
        help="Suffix appended to the output filenames, e.g. '_b' -> params_b_1cpu.txt. "
             "A task reads its params line when it starts, so use a fresh suffix "
             "while tasks of an earlier array are still pending.",
    )
    parser.add_argument(
        "--samplings", type=int, nargs="+", default=SAMPLING_IDS, choices=SAMPLING_IDS,
        help="Only emit combos of these sampling ids (default: all).",
    )
    parser.add_argument(
        "--running", type=Path,
        help="File with the params line of every running job, one per line.",
    )
    parser.add_argument("--project-hours", type=float,
                        help="Hours the running jobs still run.")
    parser.add_argument("--slowdown", type=float, default=2.0,
                        help="Assumed slowdown of the remaining queries over the current bucket, "
                             "for sizing the slices (default: 2).")
    parser.add_argument("--slice-days", type=float, default=4.0,
                        help="Target run time of one slice in days (default: 4).")
    args = parser.parse_args()
    if (args.running is None) != (args.project_hours is None):
        parser.error("--running and --project-hours go together.")
    generate(args.suffix, args.samplings, args.running, args.project_hours or 0.0, args.slowdown, args.slice_days)
