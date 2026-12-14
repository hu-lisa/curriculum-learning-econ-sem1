"""Numerical, causal and predictive checks for the new boosting method."""

import numpy as np
import pandas as pd
import pytest

from fredpipe.selection.base import SelectionInput
from fredpipe.selection.boosting import BoostingSelector
from fredpipe.selection.boosting.core import fit_path, lagged_design, select_steps


def test_one_step_is_shrunken_univariate_least_squares():
    x = np.arange(20, dtype=float)[:, None]
    y = 3 + 2 * x[:, 0]
    fit, pred = fit_path(x, y, steps=1, learning_rate=0.1, evaluation_x=x)
    np.testing.assert_allclose(pred[:, 1], y.mean() + 0.1 * (y - y.mean()))
    np.testing.assert_allclose(fit.predict(x), pred[:, 1])
    assert fit.path[0]["sse_reduction"] > 0


def test_revisits_and_monotone_training_loss():
    x = np.arange(40, dtype=float)[:, None]
    fit, _ = fit_path(x, 7 * x[:, 0], steps=30)
    assert fit.update_counts[0] == 30
    assert np.all(np.diff(fit.train_mse) <= 1e-10)
    assert fit.train_mse[-1] < fit.train_mse[0] / 100


def test_constant_predictors_and_response_are_finite():
    x = np.ones((50, 3))
    y = np.full(50, 2.0)
    fit, _ = fit_path(x, y, steps=5)
    np.testing.assert_allclose(fit.predict(x), y)
    assert np.all(fit.gains == 0)
    steps, curve, _ = select_steps(x, y, max_steps=10, learning_rate=0.1, cv_folds=2)
    assert steps == 0
    assert all(np.isfinite(r["cv_mse"]) for r in curve)


def test_lags_use_past_months_and_do_not_bridge_gaps():
    idx = pd.period_range("2000-01", periods=8, freq="M")
    frame = pd.DataFrame({"Y": np.arange(8.0), "X": 100 + np.arange(8.0)}, index=idx)
    x, y, _ = lagged_design(frame, "Y", ["X"], 2)
    assert x.loc[idx[2], ("X", 1)] == 101
    assert x.loc[idx[2], ("X", 2)] == 100
    assert y.loc[idx[2]] == 2
    gapped = frame.drop(index=idx[3])
    x2, _, _ = lagged_design(gapped, "Y", ["X"], 2)
    assert idx[4] not in x2.index and idx[5] not in x2.index


def test_recovers_planted_leading_signal_and_excludes_future_rows():
    rng = np.random.default_rng(123)
    n = 300
    signal = rng.normal(size=n)
    y = np.roll(signal, 1) * 3 + rng.normal(scale=0.1, size=n)
    idx = pd.period_range("1980-01", periods=n, freq="M")
    frame = pd.DataFrame({"Y": y, "SIGNAL": signal, "NOISE": rng.normal(size=n)}, index=idx)
    inp = SelectionInput(
        "Y", ["SIGNAL", "NOISE"], frame, frame, pd.DataFrame(), idx[0], idx[239], 0
    )
    a = BoostingSelector(lags=2, max_steps=60).select(inp)
    assert a.selected[0] == "SIGNAL"
    changed = frame.copy()
    changed.loc[idx[240] :] = rng.normal(size=(60, 3)) * 1000
    b = BoostingSelector(lags=2, max_steps=60).select(
        SelectionInput(
            "Y", ["SIGNAL", "NOISE"], changed, changed, pd.DataFrame(), idx[0], idx[239], 0
        )
    )
    assert a.to_dict() == b.to_dict()
    assert a.diagnostics["last_training_response"] == str(idx[239])
    for fold in a.diagnostics["cv_folds"]:
        assert fold["train_last_month"] < fold["validation_first_month"]


@pytest.mark.parametrize("rate", [0, -0.1, 1.1])
def test_bad_learning_rate_rejected(rate):
    with pytest.raises(ValueError, match="learning_rate"):
        fit_path(np.arange(20.0)[:, None], np.arange(20.0), steps=2, learning_rate=rate)
