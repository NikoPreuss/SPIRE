"""Per-phase breakdown of SPIRE and SPIRE-E query time, in ms per query and in
% of the query time, from the instrumented runs of src/profile_breakdown.py
(data/benchmark_results/profile_r3/).

Phase categories:

  precomputation     embed_phase1 + embed_phase2 + seeding (per query, before the search)
  lower bounds       lb_vector + lb_per_speed + hull_build (lazy, once per visited node)
  hull matching      hull_match (SPIRE-E: per-path hull entry matching)
  forward pruning    prune (dominance test of cost + lower bound vs. the target skyline)
  label expansion    edge_alpha + expansion
  skyline insertion  insertion + alpha_update
  other              queue, queue keys, loop

Time is the uninstrumented (baseline) runtime of the same query, or the
instrumented runtime if there is none. other = time - timed phases, which
excludes the timer overhead. % = summed phase time / summed time over the
queries of a row, so long queries weigh more.

Only queries profiled for both algorithms are used (see
common.restrict_to_common_queries), unless --all-queries.

Usage:
    python src/benchmarking/plotting/revision/table_profile_breakdown.py
    python src/benchmarking/plotting/revision/table_profile_breakdown.py --by-bucket --phases
    python src/benchmarking/plotting/revision/table_profile_breakdown.py --latex
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import common  # noqa: E402

PROFILE_EXPERIMENT_ID = "profile_r3"
ALGORITHMS = ["spire", "spire_pref_embed"]
ALGORITHM_LABELS = {"spire": "SPIRE", "spire_pref_embed": "SPIRE-E"}

PHASES = [
    "embed_phase1", "embed_phase2", "seeding",
    "lb_vector", "lb_per_speed", "hull_build", "hull_match", "prune",
    "edge_alpha", "expansion", "insertion", "alpha_update",
]

CATEGORIES = {
    "precomputation": ["embed_phase1", "embed_phase2", "seeding"],
    "lower bounds": ["lb_vector", "lb_per_speed", "hull_build"],
    "hull matching": ["hull_match"],
    "forward pruning": ["prune"],
    "label expansion": ["edge_alpha", "expansion"],
    "skyline insertion": ["insertion", "alpha_update"],
}


def load(experiment_id: str) -> pd.DataFrame:
    df = common.load_experiment(experiment_id)
    if df.empty:
        sys.exit(f"no results in {common.RESULTS_DIR / experiment_id}")
    has_baseline = df["baseline_runtime_ms"].notna()
    df["time_ms"] = df["baseline_runtime_ms"].where(has_baseline, df["runtime_ms"])
    df["overhead"] = df["runtime_ms"] / df["baseline_runtime_ms"] - 1.0
    df["total_cpu_ms"] = df["cpu_ms"] + df["children_cpu_ms"]
    for phase in PHASES:
        df[phase] = df[f"{phase}_ms"]
    for category, phases in CATEGORIES.items():
        df[category] = df[phases].sum(axis=1)
    df["other"] = df["time_ms"] - df[list(CATEGORIES)].sum(axis=1)
    return df


def breakdown(df: pd.DataFrame, columns: list[str], by: list[str]) -> pd.DataFrame:
    """One row per group: n, mean time, mean ms and % of every column, mean overhead."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        total = g["time_ms"].sum()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        row["time ms"] = g["time_ms"].mean()
        row["cpu ms (instrumented)"] = g["total_cpu_ms"].mean()
        for c in columns:
            row[f"{c} ms"] = g[c].mean()
            row[f"{c} %"] = 100.0 * g[c].sum() / total
        row["timer overhead %"] = 100.0 * g["overhead"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def latex(table: pd.DataFrame, columns: list[str]) -> str:
    """Transposed tabular: one column per (graph, k, algorithm), one row per category, 'ms (%)'."""
    heads = [f"{common.GRAPH_LABELS.get(g, g)}, $k={k}$, {ALGORITHM_LABELS[a]}"
             for g, k, a in zip(table["graph_key"], table["k"], table["algorithm"])]
    lines = [r"\begin{tabular}{l" + "r" * len(heads) + "}", r"\toprule",
             " & ".join(["phase"] + heads) + r" \\", r"\midrule"]
    for c in columns:
        cells = [f"{ms:,.0f} ({pct:.1f}\\%)" for ms, pct in zip(table[f"{c} ms"], table[f"{c} %"])]
        lines.append(" & ".join([c] + cells) + r" \\")
    lines += [r"\midrule",
              " & ".join(["query time"] + [f"{ms:,.0f}" for ms in table["time ms"]]) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all-queries", action="store_true",
                        help="use every profiled query, not only those profiled for both algorithms")
    parser.add_argument("--by-bucket", action="store_true", help="one row per hop bucket as well")
    parser.add_argument("--phases", action="store_true", help="the individual timed phases instead of the categories")
    parser.add_argument("--latex", action="store_true", help="print a LaTeX tabular instead (ms per query and %%)")
    parser.add_argument("--experiment-id", default=PROFILE_EXPERIMENT_ID)
    args = parser.parse_args()

    df = load(args.experiment_id)
    if not args.all_queries:
        df = common.restrict_to_common_queries(df, ALGORITHMS)
    columns = (PHASES if args.phases else list(CATEGORIES)) + ["other"]
    by = ["graph_key", "k"] + (["bucket_target"] if args.by_bucket else []) + ["algorithm"]
    table = breakdown(df.sort_values(by), columns, by)

    if args.latex:
        print(latex(table, columns))
        return
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:,.1f}".format):
        print(table.set_index(by).T.to_string())


if __name__ == "__main__":
    main()
