"""End to end on CPU (SPEC.md §6): configs/experiments/smoke_test.yaml on a synthetic vintage CSV
generated here, then the report. Also runs the subset and derived paths through training."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from fredpipe.evaluate.results_table import COLUMNS, append_results, read_results
from fredpipe.pipeline import run_experiment
from fredpipe.report.report import build_report, error_vs_k_series
from fredpipe.selection import get_selector

REPO = Path(__file__).resolve().parents[1]
RUN_FILES = [
    "config_resolved.yaml", "selected_series.csv", "dataset/meta.json", "dataset/train_data.npy",
    "dataset/val_data.npy", "dataset/test_data.npy", "dataset/test_timestamps.npy",
    "predictions.csv", "metrics.json", "run_info.json",
]  # fmt: skip


def _yaml_with_vintage(src: Path, vintage: Path, dst: Path, **overrides) -> Path:
    cfg = yaml.safe_load(src.read_text())
    cfg["data"]["vintage"] = str(vintage)
    for k, v in overrides.items():
        cfg[k] = v
    dst.write_text(yaml.safe_dump(cfg))
    return dst


def test_smoke_test_yaml_end_to_end(tmp_path, synth_vintage, monkeypatch):
    exp_yaml = _yaml_with_vintage(
        REPO / "configs" / "experiments" / "smoke_test.yaml",
        synth_vintage,
        tmp_path / "smoke_test.yaml",
    )
    out = tmp_path / "outputs"
    summary = run_experiment(exp_yaml, outputs_root=out)
    n_runs = len(summary.plan.runs)
    # k=0 runs once (target_only) and is shared by dtw, correlation and both random-k draws
    assert n_runs == 5 and len(summary.completed) == 5

    # results table
    res = read_results(out / "results" / "results.parquet", "smoke_test")
    assert list(res.columns) == COLUMNS and len(res) == 5
    assert res["rmse"].notna().all() and (res["n_test"] == 120).all()
    assert (res["n_recession"] + res["n_expansion"] == res["n_test"]).all()
    assert set(res["selector"]) == {"target_only", "dtw", "correlation", "random_k"}
    assert set(res.loc[res.selector == "target_only", "k"]) == {0}
    assert set(res.loc[res.selector != "target_only", "k"]) == {5}

    # experiment folder layout (SPEC.md §5)
    exp = out / "runs" / "smoke_test"
    assert (exp / "experiment.yaml").exists() and len(pd.read_csv(exp / "run_list.csv")) == 5
    for f in (
        "panel_levels.parquet",
        "panel_transformed.parquet",
        "dropped_series.csv",
        "data_manifest.json",
    ):
        assert (exp / "prepared" / "INDPRO" / f).exists()
    assert (exp / "benchmarks" / "INDPRO" / "predictions.csv").exists()
    for label in ("dtw", "correlation", "random_k-d0", "random_k-d1"):
        d = exp / "selection" / "INDPRO" / label
        for f in ("selection.csv", "diagnostics.json", "group_report.csv"):
            assert (d / f).exists(), d / f
    assert (
        len(list((exp / "selection" / "INDPRO" / "dtw" / "artifacts" / "dtw_paths").glob("*.png")))
        == 2
    )
    for run_id in res["run_id"]:
        for f in RUN_FILES:
            assert (exp / run_id / f).exists(), f"{run_id}/{f}"
        pred = pd.read_csv(exp / run_id / "predictions.csv")
        assert list(pred.columns) == ["date", "y_true", "y_pred", "is_recession"]
        assert pred["date"].iloc[0] == "2015-01" and pred["date"].iloc[-1] == "2024-12"
        m = json.loads((exp / run_id / "metrics.json").read_text())
        assert {"overall", "recession", "expansion", "dm_vs_ar"} <= set(m)
    assert len(list((out / "cache" / "selection").glob("*.json"))) == 5

    # report
    rep = build_report("smoke_test", out)
    for f in ("summary_by_selector_k.csv", "error_vs_k_INDPRO.png", "group_mix_INDPRO.png"):
        assert (rep / f).exists()
    summ = pd.read_csv(rep / "summary_by_selector_k.csv")
    assert {"rmse_mean", "rmse_sd", "n_seeds", "n_draws"} <= set(summ.columns)
    # a row left over from an old run id (e.g. before a selector was edited) is not reported
    stale = res.iloc[[1]].assign(run_id="INDPRO__dtw__k5__old", rmse=99.0)
    append_results(out / "results" / "results.parquet", stale.to_dict("records"))
    build_report("smoke_test", out)
    summ2 = pd.read_csv(rep / "summary_by_selector_k.csv")
    assert summ2["rmse_mean"].max() < 99 and summ2["n_runs"].sum() == 5
    # the shared k=0 run is the first point of every ranking line and of the random-k band
    lines, points, band = error_vs_k_series(res)
    k0 = float(res.loc[res.selector == "target_only", "rmse"].mean())
    for name in ("dtw", "correlation"):
        assert list(lines[name]["k"]) == [0, 5] and lines[name]["mean"].iloc[0] == k0
    assert list(band["k"]) == [0, 5] and band["q10"].iloc[0] == band["q90"].iloc[0] == k0
    assert not points  # target_only is not drawn as a separate point

    # re-running skips finished runs and reads selections from the cache;
    # --force re-runs them and recomputes the selections (an edited selector must take effect)
    cls = get_selector("correlation")
    calls = []
    original = cls.select
    monkeypatch.setattr(cls, "select", lambda self, inp: calls.append(1) or original(self, inp))
    again = run_experiment(exp_yaml, outputs_root=out)
    assert len(again.skipped_existing) == 5 and not again.completed
    assert calls == []  # cache hit
    forced = run_experiment(exp_yaml, outputs_root=out, force=True)
    assert len(forced.completed) == 5
    assert calls == [1]  # recomputed once, then shared by every k
    # forced runs replace their rows instead of appending (6 = 5 runs + the stale row above)
    assert len(read_results(out / "results" / "results.parquet", "smoke_test")) == 6


def test_subset_and_derived_paths_end_to_end(tmp_path, synth_vintage):
    exp_yaml = _yaml_with_vintage(
        REPO / "configs" / "experiments" / "smoke_test.yaml",
        synth_vintage,
        tmp_path / "kinds.yaml",
        name="kinds_smoke",
        selection={
            "selector": ["example_pc1", "same_group", "target_only", "random_k"],
            "params": {"random_k": {"n_draws": 1}},
            "cutoff": {"type": "top_k", "k": [0, 3]},  # same_group has 5 series here
        },
        training={"epochs": 1, "patience": 1, "device": "cpu"},
    )
    out = tmp_path / "outputs"
    summary = run_experiment(exp_yaml, outputs_root=out)
    # example_pc1, same_group, target_only (also k=0 for random_k), and random_k at k=3, at
    # example_pc1's size (1 column) and at same_group's size (5)
    assert len(summary.completed) == 6
    allres = read_results(out / "results" / "results.parquet", "kinds_smoke")
    rk = allres[allres.selector == "random_k"]
    res = allres[allres.selector != "random_k"].set_index("selector")
    assert sorted(rk["k"]) == [1, 3, 5] and res.loc["same_group", "n_selected"] == 5
    assert (rk["k"] == rk["n_selected"]).all()
    assert (
        res.loc["example_pc1", "selection_kind"] == "derived" and res.loc["example_pc1", "k"] == 1
    )
    assert res.loc["target_only", "k"] == 0
    assert res.loc["same_group", "selection_kind"] == "subset"
    assert res.loc["same_group", "k"] == res.loc["same_group", "n_selected"] > 0
    exp = out / "runs" / "kinds_smoke"
    der_dir = exp / "selection" / "INDPRO" / "example_pc1"
    assert (der_dir / "derived_train.parquet").exists() and not (
        der_dir / "group_report.csv"
    ).exists()
    meta = json.loads(
        (exp / res.loc["example_pc1", "run_id"] / "dataset" / "meta.json").read_text()
    )
    assert meta["columns"] == ["INDPRO", "PC1_EXAMPLE"] and meta["kind"] == "derived"
    assert (exp / "selection" / "INDPRO" / "same_group" / "group_report.csv").exists()
    rep = build_report("kinds_smoke", out)
    assert (rep / "error_vs_k_INDPRO.png").exists()
