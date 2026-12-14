"""Regression checks for the INDPRO selectors and their shared-pipeline configurations."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import write_vintage_csv

from fredpipe.config import load_config
from fredpipe.selection import SelectionInput, SelectionResult, get_selector
from fredpipe.selection.pca_lasso.scores import factor_design
from fredpipe.selection.pca_lasso.selector import _priority


@pytest.fixture
def inp():
    rng = np.random.default_rng(137)
    months = pd.period_range("1970-01", periods=240, freq="M")
    names = [f"x{i:02}" for i in range(24)]
    frame = pd.DataFrame(rng.normal(size=(240, 24)), index=months, columns=names)
    frame["inverse"] = -frame["x00"]
    frame["target"] = 3 * frame["x01"].shift(1, fill_value=0) + rng.normal(size=240)
    return SelectionInput(
        "target", names + ["inverse"], frame, frame, pd.DataFrame(), months[0], months[-1], 7
    )


@pytest.mark.parametrize("name", ["pca_lasso", "scaled_pca_lasso"])
def test_capped_subset_and_cached_scores(inp, name, tmp_path):
    frame = inp.transformed.assign(flat=2.0, gap=np.nan)
    inp = replace(inp, transformed=frame, candidates=inp.candidates + ["flat", "gap"])
    selector = get_selector(name)(n_factors=5, correlation_cap=0.40, scoring_horizons=[1, 3])
    result = selector.select(inp)
    assert result.kind == "subset"
    assert len(set(result.selected)) == len(result.selected) == 15
    assert "x01" in result.selected
    assert (
        result.selected == selector.select(replace(inp, candidates=inp.candidates[::-1])).selected
    )
    d = result.diagnostics
    assert d["excluded"] == {"flat": "constant", "gap": "nonfinite"}
    assert "target" not in d["candidates"]
    corr = frame[result.selected].corr().abs().to_numpy()
    assert corr[np.triu_indices(15, 1)].max() == pytest.approx(d["max_abs_corr"])
    assert d["max_abs_corr"] <= 0.40
    for penalty in d["penalties"]:
        for fold in penalty["folds"]:
            end = pd.Period(fold["fit_end"], "M")
            assert end + penalty["horizon"] == pd.Period(fold["first_scored"], "M")
            assert pd.Period(fold["last_scored"], "M") <= inp.train_end
    cached = SelectionResult.from_dict(json.loads(result.to_json()))
    get_selector(name)().save_artifacts(inp, cached, tmp_path)
    rows = pd.read_csv(tmp_path / "candidate_scores.csv", index_col="series")
    assert set(rows.dropna(subset=["group"]).index) == set(result.selected)
    assert ("slope_h3" in rows) == name.startswith("scaled")


def test_scaled_slope_uses_only_observed_labels(inp):
    x = inp.transformed[inp.candidates].to_numpy(copy=True)
    y = inp.transformed.target.to_numpy(copy=True)
    stop, h = 90, 3
    design, weights = factor_design(x, y, stop, h, 5, True)
    z = (x[:stop] - x[:stop].mean(axis=0)) / x[:stop].std(axis=0)
    slopes = [np.polyfit(col, y[h:stop], 1)[0] for col in z[:-h].T]
    np.testing.assert_allclose(weights, slopes)
    x[stop:] *= 100
    y[stop:] += 999
    changed, new_weights = factor_design(x, y, stop, h, 5, True)
    np.testing.assert_allclose(new_weights, weights)
    np.testing.assert_allclose(changed[:stop], design[:stop])


def test_residual_slots_fall_back_to_common():
    scores = pd.DataFrame({"common": [4, 3, 2, 1], "residual": [0, 0, 0, 0]}, index=list("ABCD"))
    picks, _ = _priority(scores, 1, 1, 1)
    assert picks == {"A": "common", "B": "common", "C": "common"}
    scores.loc["D", "residual"] = 1
    picks, priority = _priority(scores, 1, 1, 1)
    assert picks == {"D": "both", "A": "common", "B": "common"}
    assert priority == list("DABC")


def test_random_control_filters_same_permutation_including_negative_duplicates(inp):
    original = get_selector("random_k")().select(inp).selected
    selector = get_selector("random_capped")
    assert selector(correlation_cap=None).select(inp).selected == original
    result = selector(correlation_cap=0.4).select(inp)
    first, second = [s for s in original if s in {"inverse", "x00"}]
    assert result.selected == [s for s in original if s != second]
    assert result.diagnostics["blocked_by"] == {second: first}
    assert result.selected != selector().select(replace(inp, seed=0)).selected


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"correlation_cap": 0}, "admitted"),
        ({"n_factors": 0}, "n_factors"),
        ({"scoring_horizons": [1, 1]}, "distinct"),
        ({"scoring_horizons": [60]}, "Too few"),
        ({"common_k": 25}, "eligible"),
    ],
)
def test_infeasible_selections_fail_explicitly(inp, params, message):
    with pytest.raises(ValueError, match=message):
        get_selector("pca_lasso")(**params).select(inp)


def test_refuses_months_outside_training_window(inp):
    with pytest.raises(ValueError, match="training months"):
        get_selector("scaled_pca_lasso")().select(replace(inp, train_end=inp.train_end - 1))


@pytest.mark.parametrize("baseline", [False, True])
def test_indpro_run_plan(baseline, synth_levels, tmp_path):
    from fredpipe.pipeline import plan_experiment

    # The default synthetic vintage has only seven mutually diverse series.
    # Give the planner enough independent positive series for a 15-series cap.
    independent = pd.DataFrame(
        np.random.default_rng(31).normal(100, 2, synth_levels.shape),
        index=synth_levels.index,
        columns=synth_levels.columns,
    )
    vintage = write_vintage_csv(tmp_path / "fred-md-2099-01.csv", independent)
    name = "pca_lasso_indpro_baseline" if baseline else "pca_lasso_indpro"
    cfg = load_config(f"configs/experiments/{name}.yaml")
    cfg = replace(cfg, data=replace(cfg.data, vintage=str(vintage)))
    plan = plan_experiment(cfg, outputs_root=tmp_path)
    counts = {"target_only": 5, "pca_lasso": 5, "random_k": 100, "correlation": 5}
    if not baseline:
        counts.update(scaled_pca_lasso=5, random_capped=100)
    assert plan.table.selector.value_counts().to_dict() == counts
    assert cfg.dataset.role == "pooled"
    assert cfg.dataset.horizons == [1]
