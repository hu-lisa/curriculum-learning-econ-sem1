"""End to end on CPU (SPEC.md §6): configs/experiments/smoke_test.yaml on a synthetic vintage CSV
generated here, then the report. Also runs the subset and derived paths through training."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from fredpipe.evaluate.results_table import COLUMNS, read_results
from fredpipe.pipeline import run_experiment
from fredpipe.report.report import build_report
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
    assert n_runs == 8 and len(summary.completed) == 8

    # results table
    res = read_results(out / "results" / "results.parquet", "smoke_test")
    assert list(res.columns) == COLUMNS and len(res) == 8
    assert res["rmse"].notna().all() and (res["n_test"] == 120).all()
    assert set(res["selector"]) == {"dtw", "correlation", "random_k"}
    assert sorted(res["k"].unique()) == [0, 5]

    # experiment folder layout (SPEC.md §5)
    exp = out / "runs" / "smoke_test"
    assert (exp / "experiment.yaml").exists() and len(pd.read_csv(exp / "run_list.csv")) == 8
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
    assert len(list((out / "cache" / "selection").glob("*.json"))) == 4

    # report
    rep = build_report("smoke_test", out)
    for f in ("summary_by_selector_k.csv", "error_vs_k_INDPRO.png", "group_mix_INDPRO.png"):
        assert (rep / f).exists()
    summ = pd.read_csv(rep / "summary_by_selector_k.csv")
    assert {"rmse_mean", "rmse_sd", "n_seeds", "n_draws"} <= set(summ.columns)

    # re-running skips finished runs and reads selections from the cache;
    # --force re-runs them and recomputes the selections (an edited selector must take effect)
    cls = get_selector("correlation")
    calls = []
    original = cls.select
    monkeypatch.setattr(cls, "select", lambda self, inp: calls.append(1) or original(self, inp))
    again = run_experiment(exp_yaml, outputs_root=out)
    assert len(again.skipped_existing) == 8 and not again.completed
    assert calls == []  # cache hit
    forced = run_experiment(exp_yaml, outputs_root=out, force=True)
    assert len(forced.completed) == 8
    assert calls == [1]  # recomputed once, then shared by every k
    assert (
        len(read_results(out / "results" / "results.parquet", "smoke_test")) == 8
    )  # replaced, not appended


def test_subset_and_derived_paths_end_to_end(tmp_path, synth_vintage):
    exp_yaml = _yaml_with_vintage(
        REPO / "configs" / "experiments" / "smoke_test.yaml",
        synth_vintage,
        tmp_path / "kinds.yaml",
        name="kinds_smoke",
        selection={"selector": ["example_pc1", "same_group", "target_only"]},
        training={"epochs": 1, "patience": 1, "device": "cpu"},
    )
    out = tmp_path / "outputs"
    summary = run_experiment(exp_yaml, outputs_root=out)
    assert len(summary.completed) == 3
    res = read_results(out / "results" / "results.parquet", "kinds_smoke").set_index("selector")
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
