"""Generate jobscripts/params<suffix>_alpha_widths.txt: SPIRE-I runs with the
wider alpha intervals iqr2 and iqr (experiment_r1.ALPHA_WIDTHS); the default
width iqr4 is covered by generate_params.py.

All graphs, k in experiment_r1.ALPHA_K_VALUES, all samplings and queries. DIMACS
at k = 2 is skipped: its alpha borders have IQR = 0, so every width gives the
same single-point interval as iqr4.

Combos with all queries present are skipped, so rerunning continues after
interrupted jobs. Each combo is split into N interleaved slices, N chosen so
that a slice takes about --slice-days, estimated from the iqr4 runtimes of the
missing queries times WIDTH_SLOWDOWN (queries without an iqr4 result count
with the slowest iqr4 time).

Run from the project root, then submit with 1 CPU:
    python jobscripts/generate_params_alpha_widths.py
    sbatch --cpus-per-task=1 --array=0-N jobscripts/array_job.sh jobscripts/params_alpha_widths.txt
"""
import sys
import csv
import math
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarking.experiment_r1 import (
    OCEAN_GRAPH_FAMILY,
    OCEAN_RESOLUTIONS,
    DIMACS_FAMILIES,
    ALPHA_K_VALUES,
    ALPHA_ALGORITHM,
    ALPHA_WIDTHS,
    DEFAULT_ALPHA_WIDTH,
)
from benchmarking.experiment import SAMPLING_IDS
from benchmarking.paths import result_path_v2
from benchmarking.results import combo_files

HERE = Path(__file__).parent

WIDTHS = ["iqr2", "iqr"]
WIDTH_SLOWDOWN = {"iqr2": 3.0, "iqr": 5.0}  # conservative runtime factor relative to iqr4
N_QUERIES = 350


def _rows(path: Path) -> list[dict]:
    rows = []
    for p in combo_files(path):
        with p.open("r", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def _combos():
    """(width, graph family, resolution, k, sampling, params line without the query range)"""
    for width in WIDTHS:
        for sid in SAMPLING_IDS:
            for res in OCEAN_RESOLUTIONS:
                for k in ALPHA_K_VALUES:
                    yield width, OCEAN_GRAPH_FAMILY, res, k, sid, f"--domain ocean --resolution {res}"
            for name, family in DIMACS_FAMILIES.items():
                for k in ALPHA_K_VALUES:
                    if k != 2:
                        yield width, family, None, k, sid, f"--domain dimacs --dimacs {name}"


def generate(suffix: str, slice_days: float) -> None:
    lines = []
    n_done = 0
    for width, family, res, k, sid, graph_args in _combos():
        done = {(row["source"], row["target"])
                for row in _rows(result_path_v2(ALPHA_WIDTHS[width][1], ALPHA_ALGORITHM, family, res, k, sid))}
        if len(done) >= N_QUERIES:
            n_done += 1
            continue

        base = _rows(result_path_v2(ALPHA_WIDTHS[DEFAULT_ALPHA_WIDTH][1], ALPHA_ALGORITHM, family, res, k, sid))
        base_hours = {(row["source"], row["target"]): float(row["runtime_ms"]) / 3.6e6 for row in base}
        slowest = max(base_hours.values(), default=0.0)
        missing = [h for pair, h in base_hours.items() if pair not in done]
        missing_hours = sum(missing) + (N_QUERIES - len(done) - len(missing)) * slowest
        work_hours = missing_hours * WIDTH_SLOWDOWN[width]
        n_slices = max(1, math.ceil(work_hours / (slice_days * 24)))

        line = (f"--algorithm {ALPHA_ALGORITHM} {graph_args} --k {k} --sampling {sid} "
                f"--alpha-width {width} --start-index 0")
        lines.extend(f"{line} --slice {i}/{n_slices}" for i in range(n_slices))
        print(f"{width:<4} {family:<10} res={str(res):<4} k={k:>2} s={sid}: {N_QUERIES - len(done):>3} queries open, "
              f"~{work_hours:7.1f} h -> {n_slices} slice(s)")

    out = HERE / f"params{suffix}_alpha_widths.txt"
    out.write_text("".join(l + "\n" for l in lines), encoding="utf-8")
    print(f"{len(lines)} jobs -> {out.name}  (array 0-{len(lines) - 1}, --cpus-per-task=1), "
          f"{n_done} combos already complete (skipped)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suffix", default="",
                        help="Suffix appended to the output filename, see generate_params.py --suffix.")
    parser.add_argument("--slice-days", type=float, default=4.0,
                        help="Target run time of one slice in days (default: 4; array_job.sh wall: 5 days).")
    args = parser.parse_args()
    generate(args.suffix, args.slice_days)
