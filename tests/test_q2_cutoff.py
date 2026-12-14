"""DTW experiment v1, Q2 (fredpipe.analysis.cutoff): F4 cutoff rule, Holm, DM families.

The experiment folder is fabricated: each setting's forecast error is a fixed shock series
scaled so every seed's RMSE is exactly the planted value, giving a known U-shape in k.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from fredpipe.analysis import cutoff as co
from fredpipe.analysis.stats import holm
from fredpipe.evaluate.dm_test import dm_test

DATES = pd.period_range("2008-01", "2024-12", freq="M")
SEED_OFFSETS = (-0.02, 0.0, 0.02)  # per-seed RMSE = planted + offset: sd 0.02, se 0.02/sqrt(3)
DTW = {"1": 1.15, "2": 1.05, "5": 1.00, "10": 1.008, "all": 1.50}  # best 5, 1-se cutoff 10
TARGET_ONLY = 1.30  # k = 0
RANDOM_MEAN = {"1": 1.20, "2": 1.12, "5": 1.10, "10": 1.00, "all": 1.50}
DRAW_OFFSETS = (-0.03, -0.01, 0.01, 0.03)
N_SEL = {"0": 0, "1": 1, "2": 2, "5": 5, "10": 10, "all": 20}


def _write_run(exp, run_id, y, shock, rmse, n_sel, rec):
    d = exp / run_id
    d.mkdir(parents=True)
    e = shock / np.sqrt(np.mean(shock**2)) * rmse
    pd.DataFrame(
        {"date": [str(p) for p in DATES], "y_true": y, "y_pred": y - e, "is_recession": rec}
    ).to_csv(d / "predictions.csv", index=False)
    pd.DataFrame(
        {"order": range(1, n_sel + 1), "mnemonic": [f"X{i}" for i in range(n_sel)]}
    ).to_csv(d / "selected_series.csv", index=False)


def build_experiment(root, *, skip=()):
    rng = np.random.default_rng(42)
    exp = root / "runs" / "fake"
    exp.mkdir(parents=True)
    y = rng.normal(0, 1, len(DATES))
    rec = np.zeros(len(DATES), dtype=bool)
    rec[(DATES >= pd.Period("2008-01", "M")) & (DATES <= pd.Period("2009-06", "M"))] = True
    rec[(DATES >= pd.Period("2020-03", "M")) & (DATES <= pd.Period("2020-04", "M"))] = True
    rows = []

    def add(selector, k, draw, rmse, n_sel, kind):
        shock = rng.normal(0, 1, len(DATES))  # one shock per setting, shared by its seeds
        for s, off in enumerate(SEED_OFFSETS):
            rid = f"{selector}_{k}_{draw}_{s}"
            if rid in skip:
                continue
            _write_run(exp, rid, y, shock, rmse + off, n_sel, rec)
            rows.append(
                {"run_id": rid, "target": "INDPRO", "selector": selector, "draw": draw,
                 "kind": kind, "k": k, "model": "SmallMLP", "input_len": 12, "seed": s,
                 "note": ""}
            )  # fmt: skip

    add("target_only", None, None, TARGET_ONLY, 0, "subset")
    for k, v in DTW.items():
        add("dtw", k, None, v, N_SEL[k], "ranking")
        add("correlation", k, None, v + 0.05, N_SEL[k], "ranking")
        for d, off in enumerate(DRAW_OFFSETS):
            add("random_k", k, d, RANDOM_MEAN[k] + off, N_SEL[k], "ranking")
    add("same_group", None, None, 1.10, 3, "subset")
    add("all", None, None, 1.20, 20, "subset")
    pd.DataFrame(rows).to_csv(exp / "run_list.csv", index=False)
    b = exp / "benchmarks" / "INDPRO"
    b.mkdir(parents=True)
    ar_shock = rng.normal(0, 1, len(DATES))
    pd.DataFrame(
        {"date": [str(p) for p in DATES], "y_true": y, "random_walk": y,
         "mean": y, "ar": y - ar_shock / np.sqrt(np.mean(ar_shock**2)) * 1.1}
    ).to_csv(b / "predictions.csv", index=False)  # fmt: skip
    # a stale run folder (old id, not in the run list) must be ignored
    _write_run(exp, "dtw_5_old_0", y, rng.normal(0, 1, len(DATES)), 0.1, 5, rec)
    return exp


def test_holm_matches_hand_computation():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(holm([0.01, np.nan, 0.04]), [0.02, np.nan, 0.04])
    np.testing.assert_allclose(holm([0.5, 0.6]), [1.0, 1.0])  # capped at 1
    assert np.isnan(holm([np.nan])).all()


def test_one_sided_dm_halves_the_two_sided_p():
    rng = np.random.default_rng(0)
    e2 = rng.normal(0, 1, 200)
    e1 = rng.normal(0, 1.3, 200)
    s, p2 = dm_test(e1, e2)
    _, pg = dm_test(e1, e2, alternative="greater")
    _, pl = dm_test(e1, e2, alternative="less")
    assert s > 0 and pg == pytest.approx(p2 / 2) and pg + pl == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dm_test(e1, e2, alternative="bigger")


def test_one_se_rule_and_helpers():
    ks = ["0", "1", "2", "5", "10", "all"]
    mean = np.array([1.3, 1.15, 1.05, 1.0, 1.008, 1.5])
    se = np.full(6, 0.0115)
    r = co.one_se_rule(ks, mean, se)
    assert r["best_k"] == "5" and r["cutoff_1se"] == "10"
    assert r["threshold"] == pytest.approx(1.0115)
    assert co.first_significant_above(ks, "5", {"10": 0.2, "all": 0.001}) == "all"
    assert co.first_significant_above(ks, "5", {"10": 0.2, "all": 0.06}) is None
    assert (
        co.stops_beating_random(
            ks, dict(zip(ks, mean, strict=True)), {"1": 1.2, "2": 1.1, "5": 0.9}
        )
        == "5"
    )


def test_planted_u_shape_end_to_end(tmp_path):
    build_experiment(tmp_path)
    s = co.run_q2("fake", tmp_path, tmp_path / "q2")
    p = s["primary"]
    assert p["best_k"] == "5"
    assert p["best_rmse_mean"] == pytest.approx(1.0)
    assert p["best_rmse_se"] == pytest.approx(0.02 / math.sqrt(3))
    assert p["cutoff_1se"] == "10"
    assert p["detrimental_from"] == "all"
    assert p["dtw_stops_beating_random"] == "10"
    assert s["secondary"]["period"] == "covid_excluded"
    assert s["runs"]["with_predictions"] == len(pd.read_csv(tmp_path / "runs/fake/run_list.csv"))

    out = tmp_path / "q2"
    for f in ("by_selector_k.csv", "dm_tests.csv", "cutoff_summary.json", co.PLOT_NAME,
              co.SUMMARY_NAME):  # fmt: skip
        assert (out / f).exists(), f
    assert co.SUMMARY_NAME == "dtw_q2_summary.md"
    assert json.loads((out / "cutoff_summary.json").read_text())["primary"]["best_k"] == "5"

    by = pd.read_csv(out / "by_selector_k.csv", dtype={"k": str, "draw": str})
    row = by[(by.selector == "dtw") & (by.k == "10") & (by.period == "overall")].iloc[0]
    assert row.n_seeds == 3 and row.n_months == len(DATES) and row.n_selected == 10
    assert row.rmse_mean == pytest.approx(1.008) and row.rmse_sd == pytest.approx(0.02)
    assert row.rel_rmse_ar == pytest.approx(1.008 / 1.1)
    periods = by[(by.selector == "dtw") & (by.k == "10")].set_index("period")["n_months"]
    assert periods["recession"] == 20 and periods["expansion"] == len(DATES) - 20
    assert periods["covid_excluded"] == len(DATES) - 16
    band = by[(by.selector == "random_k") & (by.draw == "across_draws") & (by.period == "overall")]
    assert band.set_index("k").at["10", "rmse_p10_draws"] == pytest.approx(
        np.percentile([0.97, 0.99, 1.01, 1.03], 10)
    )
    assert "dtw_5_old" not in set(pd.read_csv(out / "by_selector_k.csv")["selector"])

    dm = pd.read_csv(out / "dm_tests.csv", dtype={"k": str})
    fams = dm[dm.period == "overall"].groupby("family")["k"].apply(list).to_dict()
    assert fams["1 dtw vs target_only"] == ["1", "2", "5", "10", "all"]  # no k=0
    assert fams["2 dtw vs random_k"] == ["1", "2", "5", "10", "all"]
    assert fams["3 best_k vs larger k"] == ["10", "all"]
    f3 = dm[(dm.family.str.startswith("3")) & (dm.period == "overall")]
    np.testing.assert_allclose(f3["p_holm"], holm(f3["p_raw"]))
    assert (f3["alternative"] == "greater").all()
    f2 = dm[(dm.family.str.startswith("2")) & (dm.period == "overall")].set_index("k")
    assert f2.at["10", "share_draws_above_dtw"] == pytest.approx(0.5)  # 1.01, 1.03 > 1.008
    assert f2.at["1", "share_draws_above_dtw"] == pytest.approx(1.0)


def test_missing_runs_are_reported_not_fatal(tmp_path):
    build_experiment(tmp_path, skip={"dtw_10_None_2"})
    # the run list still names the missing run
    rl = pd.read_csv(tmp_path / "runs/fake/run_list.csv")
    rl.loc[len(rl)] = {**rl.iloc[0].to_dict(), "run_id": "dtw_10_None_2", "selector": "dtw",
                       "k": "10", "seed": 2}  # fmt: skip
    rl.to_csv(tmp_path / "runs/fake/run_list.csv", index=False)
    s = co.run_q2("fake", tmp_path, tmp_path / "q2")
    assert s["runs"]["missing_predictions"] == 1
    by = pd.read_csv(tmp_path / "q2/by_selector_k.csv", dtype={"k": str})
    assert by[(by.selector == "dtw") & (by.k == "10")]["n_seeds"].eq(2).all()
    assert "Missing predictions" in (tmp_path / "q2" / co.SUMMARY_NAME).read_text()
