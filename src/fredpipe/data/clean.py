"""Cleaning (F8–F10). Every statistic is fitted on TRAINING months only.

Order of operations (on the transformed view unless stated):

1. Outliers (``iqr10``): a value more than 10 IQR from the training median becomes missing.
   The median and IQR come from training months; the rule is then applied to all months.
2. Drop series whose share of missing training months exceeds ``max_missing_train``.
3. Missing values:
   - ``ffill``: forward fill inside each split separately (never across a split boundary),
     for both views. Any gap left at the start of the training split (late-starting series)
     is filled with that series' training median (transformed view only).
   - ``drop_rows``: no filling. Series with interior gaps are dropped; then leading months in
     which any kept series is missing are removed, moving the training start forward.
4. ``require_full_test``: drop series that still have missing values in val or test.

The target is never dropped: if it fails a rule, cleaning raises an error instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fredpipe.config import CleaningConfig
from fredpipe.data.split import SplitDates, segment_labels, segment_mask

IQR_MULTIPLE = 10.0


@dataclass
class CleaningResult:
    """Cleaned views plus a log of what was changed or dropped."""

    transformed: pd.DataFrame
    levels: pd.DataFrame
    split: SplitDates
    dropped: pd.DataFrame  # columns: mnemonic, reason
    n_outliers: dict[str, int] = field(default_factory=dict)
    n_train_median_filled: dict[str, int] = field(default_factory=dict)


def outlier_mask(
    df: pd.DataFrame, split: SplitDates, multiple: float = IQR_MULTIPLE
) -> pd.DataFrame:
    """Boolean frame: True where ``|x − median_train| > multiple × IQR_train``.

    Series with a zero training IQR are never flagged (the rule is undefined for them).
    """
    train = df[segment_mask(df.index, split, "train")]
    med = train.median()
    iqr = train.quantile(0.75) - train.quantile(0.25)
    dev = (df - med).abs()
    thresh = multiple * iqr
    mask = dev.gt(thresh, axis=1)
    mask.loc[:, (iqr <= 0) | iqr.isna()] = False
    return mask & df.notna()


def ffill_within_splits(df: pd.DataFrame, split: SplitDates) -> pd.DataFrame:
    """Forward-fill each split separately, so no value crosses a split boundary."""
    labels = segment_labels(df.index, split)
    return df.groupby(labels.to_numpy(), sort=False, group_keys=False).ffill()


def clean(
    transformed: pd.DataFrame,
    levels: pd.DataFrame,
    split: SplitDates,
    cfg: CleaningConfig,
    target: str,
) -> CleaningResult:
    """Apply the cleaning rules (see module docstring). Inputs cover exactly the panel window."""
    tr = transformed.copy()
    lv = levels.copy()
    dropped: list[tuple[str, str]] = []

    def drop(cols: list[str], reason: str) -> None:
        nonlocal tr, lv
        if target in cols:
            raise ValueError(f"target {target} fails cleaning rule: {reason}")
        for c in cols:
            dropped.append((c, reason))
        tr = tr.drop(columns=cols)
        lv = lv.drop(columns=cols)

    # 1. outliers
    n_out: dict[str, int] = {}
    if cfg.outliers == "iqr10":
        m = outlier_mask(tr, split)
        n_out = {c: int(v) for c, v in m.sum().items() if v}
        tr = tr.mask(m)

    # 2. missing share in training months
    train_mask = segment_mask(tr.index, split, "train")
    share = tr[train_mask].isna().mean()
    too_many = share[share > cfg.max_missing_train]
    for c, s in too_many.items():
        drop([c], f"missing share in train {s:.3f} > {cfg.max_missing_train}")

    # 3. missing values
    filled: dict[str, int] = {}
    if cfg.missing == "ffill":
        tr = ffill_within_splits(tr, split)
        lv = ffill_within_splits(lv, split)
        train_mask = segment_mask(tr.index, split, "train")
        med = tr[train_mask].median()
        for c in tr.columns:
            gap = train_mask & tr[c].isna().to_numpy()
            if gap.any():
                filled[c] = int(gap.sum())
                tr.loc[gap, c] = med[c]
    else:  # drop_rows
        interior = []
        for c in tr.columns:
            s = tr[c]
            first = s.first_valid_index()
            if first is None or s.loc[first:].isna().any():
                interior.append(c)
        if interior:
            drop(interior, "interior missing values (missing=drop_rows)")
        complete = tr.notna().all(axis=1)
        if not complete.any():
            raise ValueError("no month has every kept series observed")
        new_start = complete.idxmax()
        if new_start > split.train[0]:
            if new_start >= split.train[1]:
                raise ValueError(
                    f"drop_rows would remove the whole training period (first complete {new_start})"
                )
            tr = tr.loc[new_start:]
            lv = lv.loc[new_start:]
            split = SplitDates(train=(new_start, split.train[1]), val=split.val, test=split.test)

    # 4. val/test completeness
    if cfg.require_full_test:
        vt = ~segment_mask(tr.index, split, "train")
        bad = [c for c in tr.columns if tr.loc[vt, c].isna().any()]
        if bad:
            drop(bad, "missing values in val/test after filling")

    dropped_df = pd.DataFrame(dropped, columns=["mnemonic", "reason"])
    return CleaningResult(
        transformed=tr,
        levels=lv,
        split=split,
        dropped=dropped_df,
        n_outliers=n_out,
        n_train_median_filled=filled,
    )


def describe(result: CleaningResult) -> dict:
    """Small JSON-ready summary for data_manifest.json."""
    return {
        "n_outliers_removed": int(sum(result.n_outliers.values())),
        "outliers_by_series": result.n_outliers,
        "train_gaps_filled_with_median": result.n_train_median_filled,
        "n_dropped": int(len(result.dropped)),
        "any_missing_left": bool(np.isnan(result.transformed.to_numpy(dtype=float)).any()),
    }
