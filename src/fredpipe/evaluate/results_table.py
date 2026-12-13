"""The shared results table ``outputs/results/results.parquet`` (F46; SPEC.md §5)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = [
    "experiment", "run_id", "target", "selector", "selection_kind", "selector_params_json", "draw",
    "k", "n_selected", "role", "model", "model_params_json", "input_len", "horizon", "seed",
    "train_end", "val_end", "test_start", "test_end", "vintage_sha", "git_commit", "rmse", "mae",
    "mase", "rel_rmse_ar", "dm_stat", "dm_pvalue", "rmse_recession", "rmse_expansion",
    "n_recession", "n_expansion", "n_test",
    "best_epoch", "train_seconds", "created_at",
]  # fmt: skip


def append_results(path: str | Path, rows: list[dict]) -> pd.DataFrame:
    """Append rows (one per run). A row whose ``(experiment, run_id)`` already exists replaces it."""
    path = Path(path)
    new = pd.DataFrame(rows)
    missing = set(COLUMNS) - set(new.columns)
    if missing:
        raise ValueError(f"result rows lack columns {sorted(missing)}")
    new = new[COLUMNS]
    if path.exists():
        old = pd.read_parquet(path)
        both = pd.concat([old, new], ignore_index=True)
        both = both.drop_duplicates(subset=["experiment", "run_id"], keep="last")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        both = new
    both["draw"] = both["draw"].astype("Int64")
    both.to_parquet(path, index=False)
    return both


def read_results(path: str | Path, experiment: str | None = None) -> pd.DataFrame:
    """Read the results table, optionally for one experiment."""
    df = pd.read_parquet(path)
    return df if experiment is None else df[df["experiment"] == experiment].reset_index(drop=True)
