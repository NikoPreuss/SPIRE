import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def median_over_samples(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str | list[str],
    min_samples: int = 1,
) -> pd.DataFrame:
    """Collapse per-query rows to one value per group (median of sample medians).

    Takes the median over queries within each ``sampling_id`` first, then the
    median of these per-sample medians, so every sample contributes equally.
    ``value_col`` may be one column or a list. Groups with fewer than
    ``min_samples`` contributing samples are dropped.
    """
    cols = [value_col] if isinstance(value_col, str) else list(value_col)
    per_sample = (
        df.groupby(group_cols + ["sampling_id"])[cols]
        .median()
        .reset_index()
    )
    n_samples = per_sample.groupby(group_cols).size().rename("n_samples")
    agg = per_sample.groupby(group_cols)[cols].median().join(n_samples).reset_index()
    return agg[agg["n_samples"] >= min_samples].drop(columns="n_samples")
