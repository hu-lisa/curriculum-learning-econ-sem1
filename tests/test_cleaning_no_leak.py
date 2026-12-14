"""Cleaning has no leak (SPEC.md §6): changing test-period values changes no cleaned training value,
and the candidate pool is decided from training months only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fredpipe.config import CleaningConfig, ConfigError, config_from_dict
from fredpipe.data.clean import clean, describe, outlier_mask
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
    cfg = CleaningConfig(outliers=outliers, missing=missing, max_missing_train=0.10)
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


def _with_val_test_gaps(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Blank a different random set of val/test months in every series except the target, plus
    the first validation month of B and ALL test months of E."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    after = out.index > SPLIT.train[1]
    for c in "ABCDE":
        hit = after & (rng.random(len(out)) < 0.2)
        out.loc[hit, c] = np.nan
    out.loc[SPLIT.val[0], "B"] = np.nan
    out.loc[out.index >= SPLIT.test[0], "E"] = np.nan
    return out


@pytest.mark.parametrize("missing", ["ffill", "drop_rows"])
@pytest.mark.parametrize("outliers", ["iqr10", "none"])
def test_val_test_missingness_never_changes_the_pool_or_training_values(missing, outliers):
    cfg = CleaningConfig(outliers=outliers, missing=missing)
    base = _frame()
    if missing == "drop_rows":
        base.iloc[[5, 6, 50], base.columns.get_loc("A")] = 0.3
    ref = clean(base, base.cumsum(), SPLIT, cfg, "T")
    end = SPLIT.train[1]
    for seed in range(4):
        tr = _with_val_test_gaps(base, seed)
        lv = base.cumsum().where(tr.notna())
        res = clean(tr, lv, SPLIT, cfg, "T")
        assert list(res.transformed.columns) == list(ref.transformed.columns)  # same pool
        pd.testing.assert_frame_equal(res.dropped, ref.dropped)
        pd.testing.assert_frame_equal(res.transformed.loc[:end], ref.transformed.loc[:end])
        pd.testing.assert_frame_equal(res.levels.loc[:end], ref.levels.loc[:end])
        assert res.split == ref.split
        assert not res.transformed.isna().any().any()  # every later gap was filled


@pytest.mark.parametrize("missing", ["ffill", "drop_rows"])
def test_gap_at_first_validation_month_takes_the_last_training_value(missing):
    df = _frame()
    if missing == "drop_rows":
        df.iloc[[5, 6, 50], df.columns.get_loc("A")] = 0.3
    df.loc[SPLIT.val[0], "B"] = np.nan
    lv = df.cumsum()
    lv.loc[SPLIT.val[0], "B"] = np.nan
    res = clean(df, lv, SPLIT, CleaningConfig(outliers="none", missing=missing), "T")
    last_train = SPLIT.train[1]
    assert res.transformed.loc[SPLIT.val[0], "B"] == df.loc[last_train, "B"]
    assert res.levels.loc[SPLIT.val[0], "B"] == lv.loc[last_train, "B"]
    assert res.carried_forward["B"] == {"n_val_test_filled": 1, "longest_run": 1}


def test_long_carry_is_reported_and_warned_but_never_dropped():
    df = _frame()
    df.loc[df.index >= P("2014-01"), "D"] = np.nan  # last 24 test months missing
    with pytest.warns(UserWarning, match="D: a value is carried forward for 24 months"):
        res = clean(df, df, SPLIT, CleaningConfig(max_carry_months=12), "T")
    assert "D" in res.transformed.columns
    assert res.carried_forward["D"] == {"n_val_test_filled": 24, "longest_run": 24}
    assert describe(res)["series_over_max_carry"] == ["D"]


def test_old_rule_is_an_explicit_opt_in_that_warns():
    df = _frame()
    df.loc[SPLIT.test[0], "A"] = np.nan  # first test month: not fillable within its own split
    assert "A" in clean(df, df, SPLIT, CleaningConfig(), "T").transformed.columns
    with pytest.warns(UserWarning, match="uses information from after train_end"):
        res = clean(df, df, SPLIT, CleaningConfig(drop_if_missing_after_train=True), "T")
    assert "A" not in res.transformed.columns
    assert "post-training" in res.dropped.set_index("mnemonic").loc["A", "reason"]


def test_old_setting_name_fails_with_a_pointer_to_the_new_one():
    with pytest.raises(ConfigError, match="drop_if_missing_after_train"):
        config_from_dict({"name": "x", "cleaning": {"require_full_test": True}, "seeds": [0]})


def test_target_raw_is_never_filled(synth_levels, tmp_path):
    from conftest import write_vintage_csv

    from fredpipe.config import CandidatesConfig, DataConfig
    from fredpipe.data.load import load_metadata, load_vintage
    from fredpipe.data.panel import build_panel

    levels = synth_levels.copy()
    gap = P("2016-05")  # a test month
    levels.loc[gap, "INDPRO"] = np.nan
    v = load_vintage(write_vintage_csv(tmp_path / "fred-md-2099-03.csv", levels))
    cfg = DataConfig(
        vintage=str(v.path),
        metadata="data/metadata/fredmd_series.csv",
        recessions="data/metadata/nber_recessions.csv",
        targets=["INDPRO"],
        candidates=CandidatesConfig(),
        start=P("1960-01"),
        end=P("2024-12"),
        train_end=P("2004-12"),
        val_end=P("2014-12"),
    )
    panel, _ = build_panel(v, load_metadata(cfg.metadata_path), cfg, CleaningConfig(), "INDPRO")
    # tcode 5 (log difference): the missing level leaves this month and the next undefined
    assert panel.target_raw.loc[[gap, gap + 1]].isna().all()
    assert panel.target_raw.drop([gap, gap + 1]).loc["1960-03":].notna().all()
    assert panel.transformed["INDPRO"].loc[[gap, gap + 1]].notna().all()  # the model input is


def test_target_is_never_dropped():
    df = _frame()
    df.iloc[: int(0.5 * 120), 0] = np.nan
    with pytest.raises(ValueError, match="target T"):
        clean(df, df, SPLIT, CleaningConfig(), "T")


def test_drop_rules_are_logged():
    df = _frame()
    df.iloc[:30, df.columns.get_loc("E")] = np.nan  # E: 25% missing in train
    df.loc[P("2013-01"), "A"] = np.nan  # first test month missing: carried forward, NOT dropped
    res = clean(df, df, SPLIT, CleaningConfig(), "T")
    reasons = dict(zip(res.dropped["mnemonic"], res.dropped["reason"], strict=True))
    assert reasons.keys() == {"E"} and "missing share in train" in reasons["E"]
    assert res.transformed.loc[P("2013-01"), "A"] == res.transformed.loc[P("2012-12"), "A"]
    assert "C" in res.n_train_median_filled
