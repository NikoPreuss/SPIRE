from __future__ import annotations

import csv
from pathlib import Path


# Sliced runs (main_benchmark.py --start-index/--slice) each write their own file
# under parts/ next to the combo's main CSV, since concurrent appends to one file
# are not safe. Readers take the union of the main file and its parts.

def part_path(csv_path: Path, start_index: int, slice_index: int, n_slices: int,
              stop_index: int | None = None) -> Path:
    parts_dir = csv_path.parent / "parts"
    parts_dir.mkdir(exist_ok=True)
    stop = "" if stop_index is None else f"to{stop_index}"
    return parts_dir / f"{csv_path.stem}.from{start_index}{stop}.s{slice_index}of{n_slices}.csv"


def combo_files(csv_path: Path) -> list[Path]:
    """The existing result files of one combo: its main CSV first, then its part files."""
    main = [csv_path] if csv_path.exists() else []
    return main + sorted((csv_path.parent / "parts").glob(f"{csv_path.stem}.*.csv"))


def _ensure_header(csv_path: Path, header: list[str]) -> None:
    """Create csv_path with header, or check that an existing file has exactly this header,
    so rows are never appended under a different column layout."""
    if not csv_path.exists():
        with csv_path.open("w", newline="") as f:
            csv.writer(f).writerow(header)
        return

    with csv_path.open("r", newline="") as f:
        existing = next(csv.reader(f), None)
    if existing != header:
        raise ValueError(
            f"{csv_path} has a different header than expected; move it away or rerun into a new file."
            f" found: {existing}, expected: {header}"
        )


HEADER_V2 = [
    "algorithm",
    "graph_family",
    "resolution",
    "k",
    "sampling_id",
    "run_id",
    "bucket_target",
    "actual_hops",
    "source",
    "target",
    "runtime_ms",
    "embedding_build_ms",
    "generated_labels",
    "seeded_labels",
    "nodes_visited",
    "dominance_checks",
    "queue_pushes",
    "queue_pops",
    "skyline_size",
    "peak_rss_kb",
]


def ensure_results_file_v2(csv_path: Path) -> None:
    _ensure_header(csv_path, HEADER_V2)


def append_result_v2(
    csv_path: Path,
    *,
    algorithm: str,
    graph_family: str,
    resolution: int | None,
    k: int,
    sampling_id: int,
    run_id: int,
    query,
    stats,
    peak_rss_kb: int,
) -> None:
    with csv_path.open("a", newline="") as f:
        csv.writer(f).writerow([
            algorithm,
            graph_family,
            resolution,
            k,
            sampling_id,
            run_id,
            query.bucket_target,
            query.hop_distance,
            query.source,
            query.target,
            stats.runtime_ms,
            stats.embedding_build_ms,
            stats.generated_labels,
            stats.seeded_labels,
            stats.nodes_visited,
            stats.dominance_checks,
            stats.queue_pushes,
            stats.queue_pops,
            stats.skyline_size,
            peak_rss_kb,
        ])


# HEADER_V2 plus the alpha interval (alpha_lower, alpha_upper), for spire_given_alpha.
HEADER_ALPHA = [
    "algorithm",
    "graph_family",
    "resolution",
    "k",
    "sampling_id",
    "run_id",
    "alpha_lower",
    "alpha_upper",
    "bucket_target",
    "actual_hops",
    "source",
    "target",
    "runtime_ms",
    "embedding_build_ms",
    "generated_labels",
    "seeded_labels",
    "nodes_visited",
    "dominance_checks",
    "queue_pushes",
    "queue_pops",
    "skyline_size",
    "peak_rss_kb",
]


def ensure_results_file_alpha(csv_path: Path) -> None:
    _ensure_header(csv_path, HEADER_ALPHA)


def append_result_alpha(
    csv_path: Path,
    *,
    algorithm: str,
    graph_family: str,
    resolution: int | None,
    k: int,
    sampling_id: int,
    run_id: int,
    alpha,
    query,
    stats,
    peak_rss_kb: int,
) -> None:
    with csv_path.open("a", newline="") as f:
        csv.writer(f).writerow([
            algorithm,
            graph_family,
            resolution,
            k,
            sampling_id,
            run_id,
            alpha.lower,
            alpha.upper,
            query.bucket_target,
            query.hop_distance,
            query.source,
            query.target,
            stats.runtime_ms,
            stats.embedding_build_ms,
            stats.generated_labels,
            stats.seeded_labels,
            stats.nodes_visited,
            stats.dominance_checks,
            stats.queue_pushes,
            stats.queue_pops,
            stats.skyline_size,
            peak_rss_kb,
        ])