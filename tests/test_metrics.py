"""Metrics, DM/HLN test, benchmarks and the results table (SPEC.md §3.7, §6)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fredpipe.evaluate.benchmarks import benchmark_forecasts, fit_ar
from fredpipe.evaluate.dm_test import dm_test
from fredpipe.evaluate.metrics import mae, mase, mase_scale, rmse, score_by_regime
from fredpipe.evaluate.results_table import COLUMNS, append_results, read_results


def test_dm_hln_hand_computed_h1():
    e1 = np.array([1.0, 2.0, 3.0, 4.0])
    e2 = np.array([2.0, 2.0, 2.0, 2.0])
    # d = e1^2 - e2^2 = [-3, 0, 5, 12]; mean 3.5; centred [-6.5, -3.5, 1.5, 8.5]
    gamma0 = (6.5**2 + 3.5**2 + 1.5**2 + 8.5**2) / 4  # 32.25
    dm = 3.5 / math.sqrt(gamma0 / 4)  # 1.23263
    hln = dm * math.sqrt((4 + 1 - 2 * 1 + 0) / 4)  # × sqrt(0.75)
    stat, p = dm_test(e1, e2, h=1)
    assert stat == pytest.approx(hln) and stat == pytest.approx(1.067489, rel=1e-6)
    assert p == pytest.approx(2 * stats.t.sf(hln, df=3))


def test_dm_hln_hand_computed_h2():
    e1 = np.array([1.0, 2.0, 3.0, 4.0])
    e2 = np.array([2.0, 2.0, 2.0, 2.0])
    gamma0 = 32.25
    gamma1 = ((-3.5) * (-6.5) + 1.5 * (-3.5) + 8.5 * 1.5) / 4  # 7.5625
    dm = 3.5 / math.sqrt((gamma0 + 2 * gamma1) / 4)
    hln = dm * math.sqrt((4 + 1 - 4 + 2 * 1 / 4) / 4)
    stat, _ = dm_test(e1, e2, h=2)
    assert stat == pytest.approx(hln) and stat == pytest.approx(0.622786, rel=1e-6)


def test_dm_sign_and_equal_forecasts():
    rng = np.random.default_rng(0)
    e = rng.normal(size=200)
    stat, p = dm_test(0.5 * e, e)
    assert stat < 0 and p < 0.01  # forecast 1 better → negative statistic
    assert all(math.isnan(x) for x in dm_test(e, e))  # zero variance → undefined


def test_mase_is_one_for_random_walk_on_its_scaling_sample():
    y = np.cumsum(np.random.default_rng(1).normal(size=300))
    assert mase(y[1:], y[:-1], mase_scale(y)) == pytest.approx(1.0)


def test_rmse_mae():
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert mae([0, 0], [3, -4]) == 3.5


def test_score_by_regime_splits():
    idx = pd.period_range("2020-01", periods=4, freq="M")
    y = pd.Series([0.0, 0, 0, 0], index=idx)
    yhat = pd.Series([1.0, 1, 3, 3], index=idx)
    rec = pd.Series([False, False, True, True], index=idx)
    s = score_by_regime(y, yhat, rec, scale=1.0, ar=pd.Series(1.0, index=idx))
    assert s["recession"]["rmse"] == 3.0 and s["expansion"]["rmse"] == 1.0
    assert s["recession"]["rel_rmse_ar"] == 3.0 and s["overall"]["n"] == 4


def test_ar_recovers_coefficients_and_bic_order():
    rng = np.random.default_rng(2)
    n = 3000
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.1 + 0.5 * y[t - 1] - 0.3 * y[t - 2] + rng.normal(scale=0.5)
    fit = fit_ar(y, "bic")
    assert fit.p == 2
    np.testing.assert_allclose(fit.phi, [0.5, -0.3], atol=0.05)
    assert fit_ar(y, 4).p == 4


def test_benchmarks_use_actual_lags_and_train_mean():
    idx = pd.period_range("2000-01", periods=60, freq="M")
    y = pd.Series(
        np.sin(np.arange(60) / 3.0) + np.random.default_rng(0).normal(0, 0.1, 60), index=idx
    )
    train = (idx[0], idx[39])
    test = (idx[48], idx[59])
    df, fit = benchmark_forecasts(y, train, test, ar_order=1)
    assert list(df.index) == list(idx[48:])
    np.testing.assert_allclose(df["random_walk"], y.iloc[47:59].to_numpy())
    assert (df["mean"] == y.iloc[:40].mean()).all()
    np.testing.assert_allclose(df["ar"], fit.intercept + fit.phi[0] * y.iloc[47:59].to_numpy())


def _row(run_id: str, rmse_: float, exp: str = "e") -> dict:
    r = {c: None for c in COLUMNS}
    r.update(experiment=exp, run_id=run_id, rmse=rmse_, draw=None, k=0)
    return r


def test_results_table_append_and_replace(tmp_path):
    path = tmp_path / "results" / "results.parquet"
    append_results(path, [_row("a", 1.0)])
    append_results(path, [_row("b", 2.0)])
    df = append_results(path, [_row("a", 3.0)])  # re-run replaces
    assert list(df.columns) == COLUMNS
    assert sorted(df["run_id"]) == ["a", "b"] and df.set_index("run_id").loc["a", "rmse"] == 3.0
    append_results(path, [_row("a", 9.0, exp="other")])
    assert len(read_results(path)) == 3 and len(read_results(path, "e")) == 2
    with pytest.raises(ValueError, match="lack columns"):
        append_results(path, [{"run_id": "x"}])
