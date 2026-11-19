"""Median memory of BLRSC and SPIRE per network and k, as a LaTeX table.

One row per (network, k) in TABLE_ROWS; columns Network | |V| | k | BLRSC | SPIRE |
SPIRE / BLRSC. Each query runs in its own process (jobscripts/memory.sh,
src/main_memory.py, results in data/memory/); a cell is the median over the
queries of the row of the query's peak RSS (query_peak_rss_kb), graph included,
in GB (10^9 bytes). The ratio is SPIRE's median over BLRSC's. A row without
BLRSC results (it does not finish NW at k = 20) shows OOT; a dagger marks a cell
with fewer than all N_QUERIES queries.

Also printed: per row the graph's memory (smallest rss_load_kb).

Usage:  python src/benchmarking/plotting/revision/table_memory.py [--data-dir DIR]
Output: data/plots/revision/table_memory.tex (tabular only; caption/label in the paper)
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarking.plotting.revision.common import (
    GRAPH_LABELS,
    N_BUCKETS,
    OUTPUT_DIR,
    QUERIES_PER_BUCKET,
)

# graph_key -> (graph family, resolution, |V| as printed in the paper's network table)
NETWORKS = {
    "atlantic_5": ("atlantic", 5, "77.3K"),
    "dimacs_ny": ("dimacs_ny", None, "264K"),
    "dimacs_bay": ("dimacs_bay", None, "321K"),
    "dimacs_col": ("dimacs_col", None, "436K"),
    "dimacs_nw": ("dimacs_nw", None, "1.21M"),
}

# (graph_key, k) measured, in table order; TABLE_ROWS are the rows in the paper
ROWS = (
    [("atlantic_5", k) for k in (2, 5, 10, 20)]
    + [("dimacs_ny", 10)]
    + [("dimacs_bay", k) for k in (2, 5, 10, 20)]
    + [("dimacs_col", 10)]
    + [("dimacs_nw", k) for k in (2, 5, 10, 20)]
)
TABLE_ROWS = [r for r in ROWS if r[0] in ("atlantic_5", "dimacs_bay", "dimacs_nw")]

ALGORITHMS = ["blrsc", "spire"]
SAMPLING = 0
N_QUERIES = N_BUCKETS * QUERIES_PER_BUCKET

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "memory"
OUTPUT_FILE = OUTPUT_DIR / "table_memory.tex"


def graph_name(graph_key: str) -> str:
    family, resolution, _ = NETWORKS[graph_key]
    return f"{family}_res{resolution}" if family == "atlantic" else family


def load(data_dir: Path) -> pd.DataFrame:
    runs = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in data_dir.glob("*.json")])
    if runs.empty:
        sys.exit(f"no results in {data_dir}")
    runs["gb"] = runs["query_peak_rss_kb"] * 1024 / 1e9
    return runs


def collect(runs: pd.DataFrame, rows) -> pd.DataFrame:
    records = []
    for graph_key, k in rows:
        row = runs[(runs["graph"] == graph_name(graph_key)) & (runs["k"] == k)]
        record = dict(graph_key=graph_key, k=k, n_nodes=NETWORKS[graph_key][2],
                      graph_gb=row["rss_load_kb"].min() * 1024 / 1e9 if len(row) else None)
        for a in ALGORITHMS:
            runs_a = row[row["algorithm"] == a].drop_duplicates(["source", "target"])
            record[f"{a}_gb"] = runs_a["gb"].median() if len(runs_a) else None
            record[f"{a}_n"] = len(runs_a)
        records.append(record)
    return pd.DataFrame(records)


def _gb(gb: float) -> str:
    return f"{gb:.2f}" if gb < 1 else f"{gb:.1f}"


def _cell(gb, n: int) -> str:
    if gb is None or pd.isna(gb):
        return "OOT"
    return _gb(gb) + ("$^\\dagger$" if n < N_QUERIES else "")


def to_latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.6cm}rrrrr@{}}",
        r"\toprule",
        r"Network & $|\V|$ & $k$ & BLRSC & SPIRE & SPIRE / BLRSC \\",
        r"\midrule",
    ]
    previous = None
    for row in df.itertuples():
        if previous is not None and row.graph_key != previous:
            lines.append(r"\midrule")
        first = row.graph_key != previous
        name = GRAPH_LABELS[row.graph_key] if first else ""
        n_nodes = row.n_nodes if first else ""
        ratio = f"{row.spire_gb / row.blrsc_gb:.2f}" if pd.notna(row.blrsc_gb) and pd.notna(row.spire_gb) else "--"
        lines.append(f"{name} & {n_nodes} & {row.k} & {_cell(row.blrsc_gb, row.blrsc_n)} & "
                     f"{_cell(row.spire_gb, row.spire_n)} & {ratio} \\\\")
        previous = row.graph_key
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"results of src/main_memory.py (default {DATA_DIR})")
    args = parser.parse_args()
    runs = load(args.data_dir)

    df = collect(runs, ROWS)
    with pd.option_context("display.width", 200):
        print(df.round(2).to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(to_latex(collect(runs, TABLE_ROWS)), encoding="utf-8")
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
