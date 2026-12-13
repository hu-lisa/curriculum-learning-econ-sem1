"""Cleaning (F8–F10). The candidate pool and every statistic come from TRAINING months only.

Order of operations (on the transformed view unless stated):

1. Outliers (``iqr10``): a value more than 10 IQR from the training median becomes missing.
   The median and IQR come from training months; the rule is then applied to all months.
2. Drop series whose share of missing training months exceeds ``max_missing_train``.
3. Missing values. Filling only ever carries an EARLIER value forward, never backwards, so it
   may cross the train → val → test boundaries without leaking:
   - ``ffill``: forward fill over all months, for both views. Any gap left at the very start of
     training (a late-starting series) is filled with that series' training median
     (transformed view only).
   - ``drop_rows``: no filling in training. Series with interior gaps in their TRAINING months
     are dropped; then leading months in which any kept series is missing are removed, moving
     the training start forward. Val/test gaps are forward-filled as under ``ffill``.
4. Report, never drop: for each series, how many val/test months were forward-filled and its
   longest run of carried-forward months (a warning if that run exceeds ``max_carry_months``).

Opt-in, off by default: ``drop_if_missing_after_train`` restores the old rule that drops series
with val/test values that cannot be filled within their own split. It uses information from
after ``train_end`` to choose the pool, so it logs a warning.

The target is never dropped: if it fails a rule, cleaning raises an error instead. The scoring
truth (``Panel.target_raw``) is built before cleaning and is never filled.
"""

from __future__ import annotations

import warnings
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
    # per series with any carried value in val/test: {"n_val_test_filled", "longest_run"}
    carried_forward: dict[str, dict[str, int]] = field(default_factory=dict)
    max_carry_months: int = 12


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
    """Forward-fill each split separately, so no value crosses a split boundary.

    Used only by the opt-in ``drop_if_missing_after_train`` rule (the old behaviour); normal
    cleaning forward-fills across boundaries (:func:`ffill_forward_only`)."""
    labels = segment_labels(df.index, split)
    return df.groupby(labels.to_numpy(), sort=False, group_keys=False).ffill()


def ffill_forward_only(df: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill over all months: each gap takes the last earlier observed value. Never fills
    backwards, so a value at month t depends only on months <= t."""
    return df.ffill()


def carry_report(before: pd.DataFrame, after: pd.DataFrame, split: SplitDates) -> dict:
    """For each series with a forward-filled val/test month: how many val/test months were
    filled, and the longest run of consecutive carried-forward months that reaches into val/test
    (a run that starts in training counts in full)."""
    vt = ~segment_mask(before.index, split, "train")
    out: dict[str, dict[str, int]] = {}
    for c in after.columns:
        filled = (before[c].isna() & after[c].notna()).to_numpy()
        n = int((filled & vt).sum())
        if not n:
            continue
        longest, run, touches = 0, 0, False
        for f, v in zip(filled, vt, strict=True):
            if f:
                run += 1
                touches = touches or bool(v)
                if touches:
                    longest = max(longest, run)
            else:
                run, touches = 0, False
        out[c] = {"n_val_test_filled": n, "longest_run": int(longest)}
    return out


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

    # opt-in: the old post-training drop rule, judged before the new filling
    if cfg.drop_if_missing_after_train:
        warnings.warn(
            "cleaning.drop_if_missing_after_train=true uses information from after train_end "
            "(val/test availability) to choose the candidate pool",
            stacklevel=2,
        )
        vt = ~segment_mask(tr.index, split, "train")
        probe = ffill_within_splits(tr, split) if cfg.missing == "ffill" else tr
        bad = [c for c in tr.columns if probe.loc[vt, c].isna().any()]
        if bad:
            drop(
                bad,
                "missing values in val/test that cannot be filled within their own split "
                "(drop_if_missing_after_train: uses post-training information)",
            )

    # 3. missing values (forward only; may cross split boundaries)
    before = tr.copy()
    filled: dict[str, int] = {}
    if cfg.missing == "ffill":
        tr = ffill_forward_only(tr)
        lv = ffill_forward_only(lv)
        train_mask = segment_mask(tr.index, split, "train")
        med = tr[train_mask].median()
        for c in tr.columns:
            gap = train_mask & tr[c].isna().to_numpy()
            if gap.any():
                filled[c] = int(gap.sum())
                tr.loc[gap, c] = med[c]
    else:  # drop_rows
        interior = []
        train_end = split.train[1]
        for c in tr.columns:
            s = tr[c].loc[:train_end]
            first = s.first_valid_index()
            if first is None or s.loc[first:].isna().any():
                interior.append(c)
        if interior:
            drop(interior, "interior missing values in training (missing=drop_rows)")
        before = before[list(tr.columns)]
        complete = tr.loc[:train_end].notna().all(axis=1)
        if not complete.any():
            raise ValueError("no training month has every kept series observed")
        new_start = complete.idxmax()
        if new_start > split.train[0]:
            if new_start >= split.train[1]:
                raise ValueError(
                    f"drop_rows would remove the whole training period (first complete {new_start})"
                )
            tr = tr.loc[new_start:]
            lv = lv.loc[new_start:]
            before = before.loc[new_start:]
            split = SplitDates(train=(new_start, split.train[1]), val=split.val, test=split.test)
        tr = ffill_forward_only(tr)  # training has no gaps left, so only val/test gaps change
        lv = ffill_forward_only(lv)

    # 4. report carried-forward values (never drops)
    carried = carry_report(before[list(tr.columns)], tr, split)
    for c, r in carried.items():
        if r["longest_run"] > cfg.max_carry_months:
            warnings.warn(
                f"{c}: a value is carried forward for {r['longest_run']} months into val/test "
                f"(cleaning.max_carry_months={cfg.max_carry_months}; the series is kept)",
                stacklevel=2,
            )

    dropped_df = pd.DataFrame(dropped, columns=["mnemonic", "reason"])
    return CleaningResult(
        transformed=tr,
        levels=lv,
        split=split,
        dropped=dropped_df,
        n_outliers=n_out,
        n_train_median_filled=filled,
        carried_forward=carried,
        max_carry_months=cfg.max_carry_months,
    )


def describe(result: CleaningResult) -> dict:
    """Small JSON-ready summary for data_manifest.json."""
    return {
        "n_outliers_removed": int(sum(result.n_outliers.values())),
        "outliers_by_series": result.n_outliers,
        "train_gaps_filled_with_median": result.n_train_median_filled,
        "val_test_carried_forward": result.carried_forward,
        "max_carry_months": result.max_carry_months,
        "series_over_max_carry": sorted(
            c
            for c, r in result.carried_forward.items()
            if r["longest_run"] > result.max_carry_months
        ),
        "n_dropped": int(len(result.dropped)),
        "any_missing_left": bool(np.isnan(result.transformed.to_numpy(dtype=float)).any()),
    }
