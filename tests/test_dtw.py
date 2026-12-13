"""DTW core, Franses–Wiemann features and the DTW selector (SPEC.md §3.4, §6)."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from fredpipe.selection.base import SelectionInput
from fredpipe.selection.dtw import core
from fredpipe.selection.dtw.core import average_signed_lag, dtw, dtw_from_cost, pointwise_cost
from fredpipe.selection.dtw.features import fw_cost_matrix, fw_features
from fredpipe.selection.dtw.selector import DTWSelector


def brute_force_dtw(cost: np.ndarray, window: int | None):
    """Textbook O(NM) DP with explicit loops; returns (gamma(N,M), path length of an optimal path)."""
    n, m = cost.shape
    D = [[math.inf] * (m + 1) for _ in range(n + 1)]
    L = [[0] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if window is not None and abs(i - j) > window:
                continue
            best, steps = min(
                (D[i - 1][j - 1], L[i - 1][j - 1]),
                (D[i - 1][j], L[i - 1][j]),
                (D[i][j - 1], L[i][j - 1]),
            )
            D[i][j] = cost[i - 1, j - 1] + best
            L[i][j] = steps + 1
    return D[n][m], L[n][m]


rng = np.random.default_rng(0)
PAIRS = [(rng.normal(size=n), rng.normal(size=m)) for n, m in [(8, 8), (10, 7), (6, 11), (15, 15)]]


@pytest.mark.parametrize("metric", ["abs", "squared"])
def test_distance_to_itself_is_zero(metric):
    x = rng.normal(size=40)
    assert dtw(x, x, metric=metric, window=5).distance == 0.0
    fx = fw_features(np.exp(np.cumsum(rng.normal(0, 0.01, 40))))
    assert dtw_from_cost(fw_cost_matrix(fx, fx)).distance == 0.0


@pytest.mark.parametrize("metric", ["abs", "squared"])
@pytest.mark.parametrize("window", [None, 0, 3])
def test_symmetric(metric, window):
    x, y = rng.normal(size=20), rng.normal(size=20)
    assert dtw(x, y, metric, window).distance == pytest.approx(dtw(y, x, metric, window).distance)


@pytest.mark.parametrize("metric", ["abs", "squared"])
def test_window_zero_is_pointwise_sum(metric):
    x, y = rng.normal(size=30), rng.normal(size=30)
    pw = np.abs(x - y) if metric == "abs" else (x - y) ** 2
    assert dtw(x, y, metric, window=0, normalize="n_plus_m").distance == pytest.approx(
        pw.sum() / 60
    )
    assert dtw(x, y, metric, window=0, normalize="path_length").distance == pytest.approx(
        pw.sum() / 30
    )


@pytest.mark.parametrize("use_numba", [False, True] if core.HAVE_NUMBA else [False])
@pytest.mark.parametrize("window", [None, 1, 4])
@pytest.mark.parametrize("metric", ["abs", "squared"])
@pytest.mark.parametrize("pair", range(len(PAIRS)))
def test_matches_brute_force(use_numba, window, metric, pair):
    x, y = PAIRS[pair]
    if window is not None and window < abs(len(x) - len(y)):
        with pytest.raises(ValueError, match="narrower"):
            dtw(x, y, metric, window)
        return
    cost = pointwise_cost(x, y, metric)
    ref_cost, _ = brute_force_dtw(cost, window)
    res = dtw(x, y, metric, window, normalize="n_plus_m", return_path=True, use_numba=use_numba)
    assert res.cost == pytest.approx(ref_cost)
    assert res.distance == pytest.approx(ref_cost / (len(x) + len(y)))
    # the returned path is a valid warping path whose cost equals the optimum
    p = res.path
    assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (len(x) - 1, len(y) - 1)
    steps = np.diff(p, axis=0)
    assert set(map(tuple, steps)) <= {(1, 1), (1, 0), (0, 1)}
    assert cost[p[:, 0], p[:, 1]].sum() == pytest.approx(ref_cost)
    if window is not None:
        assert np.abs(p[:, 0] - p[:, 1]).max() <= window
    # path_length normalisation divides by the number of matched pairs on that path
    pl = dtw(x, y, metric, window, normalize="path_length", use_numba=use_numba)
    assert pl.distance == pytest.approx(ref_cost / len(p))


def test_squared_matches_squared_euclidean_reference():
    """tslearn's dtw is sqrt of the squared-cost DP; compare consistently with the brute force."""
    x, y = PAIRS[3]
    ref, _ = brute_force_dtw(pointwise_cost(x, y, "squared"), None)
    assert math.sqrt(dtw(x, y, "squared").cost) == pytest.approx(math.sqrt(ref))


def test_numpy_and_numba_agree_on_large_input():
    if not core.HAVE_NUMBA:
        pytest.skip("numba not installed")
    cost = pointwise_cost(rng.normal(size=300), rng.normal(size=300))
    a = core.accumulate(cost, 12, use_numba=False)
    b = core.accumulate(cost, 12, use_numba=True)
    np.testing.assert_allclose(a, b)


def test_fw_features_hand_computed():
    x = np.array([1.0, 2.0, 4.0, 8.0, 4.0, 2.0])
    loc, glo = fw_features(x, "growth")
    np.testing.assert_allclose(loc, [[1, 1], [1, 1], [1, -0.5], [-0.5, -0.5]])
    np.testing.assert_allclose(
        glo,
        [
            [(2 - 1) / 1, (2 - 4.5) / 4.5],  # before: [1]; after: [4, 8, 4, 2]
            [(4 - 1.5) / 1.5, (4 - 14 / 3) / (14 / 3)],  # before: [1, 2]; after: [8, 4, 2]
            [(8 - 7 / 3) / (7 / 3), (8 - 3) / 3],  # before: [1, 2, 4]; after: [4, 2]
            [(4 - 3.75) / 3.75, (4 - 2) / 2],  # before: [1, 2, 4, 8]; after: [2]
        ],
    )
    # the first and last points are dropped
    assert loc.shape == (4, 2) and glo.shape == (4, 2)


def test_fw_diff_fallback_features():
    x = np.array([-1.0, 0.0, 2.0, 1.0, 3.0, -2.0])
    loc, glo = fw_features(x, "diff")
    np.testing.assert_allclose(loc[:, 0], np.diff(x)[:-1])
    np.testing.assert_allclose(loc[:, 1], np.diff(x)[1:])
    np.testing.assert_allclose(glo[0], [0 - (-1), 0 - np.mean([2, 1, 3, -2])])
    with pytest.raises(ValueError, match="positive"):
        fw_features(x, "growth")


def test_fw_cost_weights():
    fx = (np.array([[1.0, 0.0]]), np.array([[0.0, 0.0]]))
    fy = (np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]]))
    assert fw_cost_matrix(fx, fy, 1.0, 1.0)[0, 0] == 3.0
    assert fw_cost_matrix(fx, fy, 2.0, 0.5)[0, 0] == 3.0


def test_average_signed_lag_sign():
    t = np.sin(np.linspace(0, 6 * np.pi, 120))
    lead = np.r_[t[3:], np.full(3, t[-1])]  # candidate moves 3 months before the target
    res = dtw(t, lead, "abs", window=6, return_path=True)
    assert average_signed_lag(res.path) > 1.5


# ------------------------------------------------------------------ selector


def _input(frame: pd.DataFrame, tcodes: dict[str, int]) -> SelectionInput:
    meta = pd.DataFrame(
        {"description": "", "group_id": 1, "group_name": "x", "tcode": pd.Series(tcodes)}
    )
    return SelectionInput(
        target="T",
        candidates=[c for c in frame.columns if c != "T"],
        levels=frame,
        transformed=frame.diff(),
        metadata=meta,
        train_start=frame.index[0],
        train_end=frame.index[-1],
        seed=0,
    )


def _levels() -> pd.DataFrame:
    idx = pd.period_range("1990-01", periods=120, freq="M")
    r = np.random.default_rng(1)
    t = 100 * np.exp(np.cumsum(0.003 + r.normal(0, 0.01, 120)))
    return pd.DataFrame(
        {
            "T": t,
            "COPY": t * 2.0,  # same growth path, different scale
            "NOISE": 50 * np.exp(np.cumsum(r.normal(0, 0.03, 120))),
            "SPREAD": r.normal(0, 1, 120),  # has values <= 0
        },
        index=idx,
    )


def test_selector_ranks_identical_shape_first_and_guards_nonpositive():
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    res = DTWSelector(view="levels", fw_mode="growth", nonpositive="skip").select(inp)
    assert res.selected[0] == "COPY" and res.scores["COPY"] == pytest.approx(0.0, abs=1e-12)
    assert res.selected[-1] == "SPREAD" and "SPREAD" not in res.scores.index  # ranked last
    assert "nonpositive_skipped" in res.diagnostics["per_candidate"]["SPREAD"]["flags"]
    res2 = DTWSelector(view="levels", fw_mode="diff").select(inp)
    assert "SPREAD" in res2.scores.index  # diff features are defined for values <= 0
    assert np.isfinite(res2.scores.to_numpy()).all()


@pytest.mark.parametrize("fw_mode", ["growth", "diff"])
def test_one_feature_mode_per_ranking(fw_mode):
    """Distances from different feature types are on different scales, so one ranking must
    never mix them: every compared pair uses the same feature mode (here with a candidate that
    has values <= 0, which used to switch to difference features on its own)."""
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    res = DTWSelector(view="levels", fw_mode=fw_mode).select(inp)
    per = res.diagnostics["per_candidate"]
    modes = {v["feature_mode"] for v in per.values() if v["feature_mode"] is not None}
    assert modes == {fw_mode}
    assert res.diagnostics["feature_mode_counts"] == {fw_mode: len(res.scores)}
    assert all(per[m]["feature_mode"] == fw_mode for m in res.scores.index)


def test_diff_fallback_is_gone():
    with pytest.raises(ValueError, match="fw_mode: diff"):
        DTWSelector(nonpositive="diff_fallback")
    with pytest.raises(ValueError, match="fw_mode"):
        DTWSelector(fw_mode="ratio")


def test_log_levels_with_growth_features_warns(caplog):
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    with caplog.at_level("WARNING", logger="fredpipe.dtw"):
        res = DTWSelector(view="log_levels", fw_mode="growth").select(inp)
    assert any("growth rates of LOGS" in w for w in res.diagnostics["warnings"])
    assert "growth rates of LOGS" in caplog.text
    quiet = DTWSelector(view="levels", fw_mode="growth").select(inp)
    assert not any("LOGS" in w for w in quiet.diagnostics["warnings"])
    diff = DTWSelector(view="log_levels", fw_mode="diff").select(inp)
    assert not any("LOGS" in w for w in diff.diagnostics["warnings"])


@pytest.mark.parametrize("distance", ["abs", "squared"])
@pytest.mark.parametrize("view", ["levels", "log_levels", "transformed"])
def test_selector_views_and_point_distances(distance, view):
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    res = DTWSelector(view=view, distance=distance, window=6).select(inp)
    assert res.selected[0] == "COPY"  # z-normalised copy is identical in every view


def test_global_feature_uses_training_window_only():
    """The 'later points' mean must not reach past train_end: truncating input = same result."""
    lv = _levels()
    inp = _input(lv, {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    full = DTWSelector(view="levels").select(inp)
    longer = pd.concat(
        [lv, lv.iloc[-24:].set_axis(pd.period_range("2000-01", periods=24, freq="M")) * 3]
    )
    inp2 = dataclasses.replace(
        _input(longer, {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1}), train_end=lv.index[-1]
    )
    assert DTWSelector(view="levels").select(inp2).to_dict() == full.to_dict()


def test_lookback_trims_to_last_years():
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    res = DTWSelector(view="levels", lookback_years=3).select(inp)
    assert res.diagnostics["n_months"] == 36
    assert res.diagnostics["per_candidate"]["NOISE"]["n_points"] == 36


def test_target_nonpositive_with_growth_is_an_error():
    lv = _levels()
    lv["T"] = lv["SPREAD"]
    inp = _input(lv, {"T": 1, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    with pytest.raises(ValueError, match="Switch to fw_mode: diff"):
        DTWSelector(view="levels", fw_mode="growth").select(inp)
    res = DTWSelector(view="levels", fw_mode="diff").select(inp)
    assert res.selected[0] == "SPREAD"  # the target is SPREAD's copy


def test_save_artifacts_writes_table_and_plots(tmp_path):
    inp = _input(_levels(), {"T": 5, "COPY": 5, "NOISE": 5, "SPREAD": 1})
    sel = DTWSelector(view="levels", save_paths_top_n=2)
    res = sel.select(inp)
    sel.save_artifacts(inp, res, tmp_path)
    tab = pd.read_csv(tmp_path / "dtw_candidates.csv")
    assert list(tab["mnemonic"]) == res.selected and "avg_lag" in tab.columns
    assert len(list((tmp_path / "dtw_paths").glob("*.png"))) == 2
