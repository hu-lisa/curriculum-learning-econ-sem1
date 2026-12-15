"""Regression tests for the selection-specific fits and historical backtests."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fredpipe.config import expand_runs, load_config
from fredpipe.selection import SelectionInput, SelectionResult, get_selector
from fredpipe.selection.ar_sharing.fit import ARDesign, fit_pair, fit_single, make_design
from fredpipe.selection.ar_sharing.windows import (
    Fold,
    expanding_folds,
    lagged_rows,
    standardize_fold,
)


def test_slope_sharing_uses_equal_series_weights_and_separate_intercepts():
    # Each lag column has unit variance but the fitting row counts and means are unequal.
    def design(n, mean, intercept, slope):
        x = np.tile([-1.0, 1.0], n // 2)[:, None]
        return ARDesign(
            x / np.sqrt(n), slope * x[:, 0] / np.sqrt(n), np.array([mean]), intercept + slope * mean
        )

    target = design(12, 3, 2, 0.2)
    candidate = design(24, -2, -2, 0.8)
    alone = fit_single(target)
    np.testing.assert_allclose(alone, [2, 0.2])
    np.testing.assert_array_equal(fit_pair(target, candidate, 0)[0], alone)
    np.testing.assert_allclose(fit_pair(target, target, 0.5)[0], alone)
    partial = fit_pair(target, candidate, 0.5)
    np.testing.assert_allclose(partial, [[1.55, 0.35], [-2.3, 0.65]])
    shared = fit_pair(target, candidate, None)
    np.testing.assert_allclose(shared, [[1.1, 0.5], [-2.6, 0.5]])
    np.testing.assert_allclose(fit_single(target, 0.5)[1], 0.2 / 1.5)


def test_lag_rows_preserve_calendar_order_and_drop_windows_with_gaps():
    values = np.array([0, 1, 2, np.nan, 4, 5, 7, 9, 11])
    x, y = lagged_rows(values, 2)
    np.testing.assert_array_equal(x[0], [1, 0])
    assert y[0] == 2
    design = make_design(values, 2, 4)
    assert len(design.y) == 4
    np.testing.assert_allclose(design.lag_means, [5.5, 4])
    with pytest.raises(ValueError, match="4 usable AR rows"):
        make_design(values, 2, 5)


def test_four_blocks_use_prefix_only_scaling_and_outliers():
    assert expanding_folds(540, 4, 60, 12, 120) == [
        Fold(300, 360),
        Fold(360, 420),
        Fold(420, 480),
        Fold(480, 540),
    ]
    with pytest.raises(ValueError, match="Too few training months"):
        expanding_folds(300, 4, 60, 12, 120)
    raw = pd.DataFrame({"A": np.tile([-1.0, 1.0], 40)})
    fold = Fold(60, 80)
    clean, center, scale = standardize_fold(raw, fold, "iqr10")
    changed = raw.copy()
    changed.loc[60:, "A"] = 100000
    altered, new_center, new_scale = standardize_fold(changed, fold, "iqr10")
    pd.testing.assert_series_equal(center, new_center)
    pd.testing.assert_series_equal(scale, new_scale)
    pd.testing.assert_frame_equal(clean.iloc[:60], altered.iloc[:60])
    assert altered.iloc[60:, 0].tolist() == [1.0] * 20


@pytest.fixture
def ar_input():
    rng = np.random.default_rng(272)
    months = pd.period_range("1980-01", periods=240, freq="M")

    def simulate(prefit, after):
        e = rng.normal(size=len(months))
        values = np.zeros(len(months))
        for i in range(1, len(values)):
            phi = prefit if i < 160 else after
            values[i] = phi * values[i - 1] + e[i]
        return values

    good = simulate(0.85, 0.85)
    frame = pd.DataFrame(
        {
            "Y": simulate(0.15, 0.85),
            "GOOD": good,
            "TWIN": good,
            "BAD": simulate(-0.85, -0.85),
            "FLAT": 0.1,
            "LATE": np.r_[np.full(120, np.nan), rng.normal(size=120)],
        },
        index=months,
    )
    metadata = pd.DataFrame(
        {"tcode": 1, "group_id": 1, "group_name": "Example"}, index=frame.columns
    )
    return SelectionInput(
        "Y", list(frame.columns[1:]), frame, frame, metadata, months[0], months[-1], 0
    )


def _selector(name, **params):
    return get_selector(name)(
        **{"lags": 1, "n_blocks": 1, "block_months": 80, "min_fit_rows": 100, **params}
    )


@pytest.mark.parametrize("name", ["ar_sharing", "ar_shared_slopes"])
def test_signed_gain_uses_same_target_dates_and_only_earlier_candidate_data(ar_input, name):
    selector = _selector(name)
    # Missing scoring responses are omitted for the target-only baseline and all pairs.
    frame = ar_input.levels.copy()
    frame.iloc[162, frame.columns.get_loc("Y")] = np.nan
    inp = replace(ar_input, levels=frame)
    res = selector.select(inp)
    assert res.kind == "ranking" and res.higher_is_better
    assert res.selected == ["GOOD", "TWIN", "BAD"]
    assert res.scores["GOOD"] > 0 > res.scores["BAD"]
    d = res.diagnostics
    assert d["n_scored_months"] == 79
    assert d["folds"][0]["fit_end"] == str(inp.levels.index[159])
    assert d["folds"][0]["score_start"] == str(inp.levels.index[160])
    assert d["excluded"]["FLAT"]["reason"] == "constant in fit months"
    assert "usable AR rows" in d["excluded"]["LATE"]["reason"]
    baseline = d["baselines"]["target_only"]["mae"]
    assert res.scores["GOOD"] == pytest.approx(
        100 * (1 - d["candidates"]["GOOD"]["mae"] / baseline)
    )

    # Scrambling the candidates' entire scoring block does not alter any target forecast.
    changed = frame.copy()
    changed.iloc[160:, 1:] = 1000 + np.arange(80)[:, None]
    replay = replace(
        inp, levels=changed, transformed=changed, candidates=list(reversed(inp.candidates))
    )
    assert selector.select(replay).to_dict() == res.to_dict()


def test_zero_penalty_ranks_ties_and_cache_roundtrip_exports_fold_data(ar_input, tmp_path):
    selector = _selector("ar_sharing", pooling_strength=0)
    res = selector.select(ar_input)
    assert res.selected == ["BAD", "GOOD", "TWIN"]
    assert res.scores.tolist() == [0.0, 0.0, 0.0]
    assert res.diagnostics["n_positive"] == 0
    cached = SelectionResult.from_dict(json.loads(res.to_json()))
    selector.save_artifacts(ar_input, cached, tmp_path)
    assert pd.read_csv(tmp_path / "candidate_scores.csv").mnemonic.tolist() == res.selected
    assert pd.read_csv(tmp_path / "target_folds.csv").n_scored.tolist() == [80]
    assert len(pd.read_csv(tmp_path / "candidate_folds.csv")) == 3
    assert set(pd.read_csv(tmp_path / "excluded.csv").mnemonic) == {"FLAT", "LATE"}


def test_refuses_months_after_train_and_reports_unusable_target(ar_input):
    sel = _selector("ar_sharing")
    with pytest.raises(ValueError, match="consecutive training months"):
        sel.select(replace(ar_input, train_end=ar_input.train_end - 1))
    with pytest.raises(ValueError, match="Target Y.*constant"):
        sel.select(replace(ar_input, levels=ar_input.levels.assign(Y=6)))


@pytest.mark.parametrize(
    "params",
    [
        {"pooling_strength": -1},
        {"pooling_strength": float("inf")},
        {"block_months": 0},
        {"lags": 2, "min_fit_rows": 2},
        {"outliers": "invalid"},
    ],
)
def test_refuses_invalid_parameters(params):
    with pytest.raises(ValueError, match=next(reversed(params))):
        get_selector("ar_sharing")(**params)


def test_pilot_run_list_uses_same_five_training_seeds_for_each_membership():
    cfg = load_config("configs/experiments/ar_sharing_indpro_pilot.yaml")
    runs = expand_runs(cfg, "fixture_vintage", "fixture_metadata")
    by_selector = pd.Series([r.selector for r in runs]).value_counts().to_dict()
    assert by_selector == {
        "target_only": 5,
        "ar_sharing": 5,
        "ar_shared_slopes": 5,
        "correlation": 5,
        "random_k": 100,
    }
    assert {(r.selector, r.k) for r in runs if r.selector != "target_only"} == {
        (name, 5) for name in cfg.selection.selector
    }
    assert len(runs) == 120 and cfg.dataset.role == "pooled" and cfg.dataset.horizons == [1]
