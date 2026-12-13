"""Forecasts are scored against the published data: the raw transformed target (tcode applied,
no outlier removal, no filling), even where cleaning changed the model's inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from conftest import SYNTH_SERIES, write_vintage_csv

from fredpipe.data.panel import read_prepared_frame
from fredpipe.data.transform import apply_tcode
from fredpipe.evaluate.metrics import rmse
from fredpipe.evaluate.results_table import read_results
from fredpipe.pipeline import run_experiment

OUTLIER_MONTH = pd.Period("2020-04", "M")  # inside the default test period (2015-01..2024-12)


def test_planted_outlier_in_test_months_is_scored_at_its_raw_value(tmp_path, synth_levels):
    levels = synth_levels.copy()
    levels.loc[OUTLIER_MONTH, "INDPRO"] *= 0.6  # a crash month: a huge negative log change
    vintage = write_vintage_csv(tmp_path / "fred-md-2099-02.csv", levels)
    raw = apply_tcode(levels["INDPRO"], SYNTH_SERIES["INDPRO"])
    raw_value = float(raw.loc[OUTLIER_MONTH])

    cfg = {
        "name": "truth_check",
        "data": {"vintage": str(vintage), "targets": ["INDPRO"]},
        "selection": {"selector": ["target_only"]},
        "training": {"epochs": 1, "patience": 1, "device": "cpu"},
        "seeds": [0],
    }
    yml = tmp_path / "truth_check.yaml"
    yml.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "outputs"
    summary = run_experiment(yml, outputs_root=out)
    assert len(summary.completed) == 1
    exp = out / "runs" / "truth_check"

    # precondition: cleaning DID change the model's input at that month
    cleaned = read_prepared_frame(exp / "prepared" / "INDPRO" / "panel_transformed.parquet")
    assert abs(float(cleaned.loc[OUTLIER_MONTH, "INDPRO"]) - raw_value) > 0.1

    def at_month(path: Path) -> pd.Series:
        df = pd.read_csv(path)
        return df.set_index("date").loc[str(OUTLIER_MONTH)]

    run_id = summary.completed[0]
    assert at_month(exp / run_id / "predictions.csv")["y_true"] == np.float64(raw_value)
    assert at_month(exp / "benchmarks" / "INDPRO" / "predictions.csv")["y_true"] == np.float64(
        raw_value
    )

    # every reported score uses that truth
    pred = pd.read_csv(exp / run_id / "predictions.csv")
    metrics = json.loads((exp / run_id / "metrics.json").read_text())
    assert np.isclose(metrics["overall"]["rmse"], rmse(pred["y_true"], pred["y_pred"]))
    row = read_results(out / "results" / "results.parquet", "truth_check").iloc[0]
    assert row["n_recession"] == metrics["n_recession"] == int(pred["is_recession"].sum())
    assert row["n_recession"] + row["n_expansion"] == row["n_test"] == len(pred)
