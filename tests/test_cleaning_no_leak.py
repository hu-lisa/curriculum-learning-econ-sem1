"""Cleaning has no leak (SPEC.md §6): changing test-period values changes no cleaned training value."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fredpipe.config import CleaningConfig
from fredpipe.data.clean import clean, ffill_within_splits, outlier_mask
from fredpipe.data.split import SplitDates

P = lambda s: pd.Period(s, "M")  # noqa: E731
SPLIT = SplitDates.from_ends(P("2000-01"), P("2009-12"), P("2012-12"), P("2015-12"))


def _frame(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", "2015-12", freq="M")
    df = pd.DataFrame(rng.normal(size=(len(idx), 6)), index=idx, columns=list("TABCDE"))
    df.iloc[[5, 6, 50], df.columns.get_loc("A")] = np.nan  # interior gaps in train
    df.iloc[:8, df.columns.get_loc("C")] = np.nan  # late starter (8 of 120 train months)
    df.iloc[70, df.columns.get_loc("D")] = 40.0  # outlier in train
    return df


@pytest.mark.parametrize("missing", ["ffill", "drop_rows"])
@pytest.mark.parametrize("outliers", ["iqr10", "none"])
def test_changing_test_values_leaves_train_unchanged(missing, outliers):
    cfg = CleaningConfig(
        outliers=outliers, missing=missing, max_missing_train=0.10, require_full_test=True
    )
    tr = _frame()
    if missing == "drop_rows":
        tr.iloc[[5, 6, 50], tr.columns.get_loc("A")] = (
            0.3  # drop_rows drops series with interior gaps
        )
    lv = tr.cumsum()
    a = clean(tr, lv, SPLIT, cfg, "T")

    rng = np.random.default_rng(99)
    test = tr.index >= SPLIT.test[0]
    tr2, lv2 = tr.copy(), lv.copy()
    # different test values on the data's own scale (wild values could make the target's first
    # test month an outlier that cannot be filled, which is a separate, loud error by design)
    tr2.loc[test] = rng.normal(size=(test.sum(), tr.shape[1]))
    lv2.loc[test] = rng.normal(size=(test.sum(), tr.shape[1]))
    assert not np.allclose(tr2.loc[test].to_numpy(), tr.loc[test].to_numpy())
    b = clean(tr2, lv2, SPLIT, cfg, "T")

    end = SPLIT.train[1]
    pd.testing.assert_frame_equal(a.transformed.loc[:end], b.transformed.loc[:end])
    pd.testing.assert_frame_equal(a.levels.loc[:end], b.levels.loc[:end])
    assert a.split == b.split


def test_outlier_stats_come_from_train_only():
    df = _frame()
    m1 = outlier_mask(df, SPLIT)
    df2 = df.copy()
    df2.loc[df.index > SPLIT.train[1], "A"] = 1e6  # huge val/test values for A
    m2 = outlier_mask(df2, SPLIT)
    assert m1.loc[: SPLIT.train[1]].equals(m2.loc[: SPLIT.train[1]])
    assert m2.loc[df.index > SPLIT.train[1], "A"].all()  # flagged with the TRAIN median/IQR
    assert m1.loc[df.index[70], "D"]  # the planted training outlier is flagged


def test_ffill_never_crosses_a_split_boundary():
    idx = pd.period_range("2009-11", "2010-02", freq="M")
    df = pd.DataFrame(
        {"A": [1.0, 2.0, np.nan, 3.0]}, index=idx
    )  # 2010-01 = first val month, missing
    out = ffill_within_splits(df, SPLIT)
    assert np.isnan(out.loc[P("2010-01"), "A"])
    assert out.loc[P("2010-02"), "A"] == 3.0


def test_target_is_never_dropped():
    df = _frame()
    df.iloc[: int(0.5 * 120), 0] = np.nan
    with pytest.raises(ValueError, match="target T"):
        clean(df, df, SPLIT, CleaningConfig(), "T")


def test_drop_rules_are_logged():
    df = _frame()
    df.iloc[:30, df.columns.get_loc("E")] = np.nan  # E: 25% missing in train
    df.loc[P("2013-01"), "A"] = np.nan  # first test month missing → cannot be ffilled
    res = clean(df, df, SPLIT, CleaningConfig(), "T")
    reasons = dict(zip(res.dropped["mnemonic"], res.dropped["reason"], strict=True))
    assert "missing share in train" in reasons["E"]
    assert "val/test" in reasons["A"]
    assert "C" in res.n_train_median_filled
