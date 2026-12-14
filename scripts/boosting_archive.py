"""Archive the completed preliminary experiment without copying model checkpoints.

Run after scripts/run.py and scripts/report.py for boosting_indpro_preliminary.
Checks saved predictions against metrics and preserves evidence for the meeting.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    name = "boosting_indpro_preliminary"
    out = Path("outputs/analysis/boosting")
    root = Path("outputs/runs") / name
    table = pd.read_parquet("outputs/results/results.parquet")
    table = table.loc[table.experiment == name].copy()
    if len(table) != 45 or table.run_id.duplicated().any():
        raise AssertionError("Expected exactly 45 distinct completed runs")
    provenance = []
    for i, row in table.iterrows():
        source = root / row.run_id
        dest = out / "neural_evidence" / row.run_id
        dest.mkdir(parents=True, exist_ok=True)
        pred = pd.read_csv(source / "predictions.csv")
        error = pred.y_true - pred.y_pred
        np.testing.assert_allclose(np.sqrt(np.mean(error**2)), row.rmse, rtol=1e-10)
        np.testing.assert_allclose(np.mean(np.abs(error)), row.mae, rtol=1e-10)
        if len(pred) != 120 or pred.date.iloc[0] != "2015-01":
            raise AssertionError("Unexpected scoring dates")
        checkpoint = next(source.glob("basicts/*/*best_val_MAE_target.pt"))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        table.loc[i, "validation_mae_clean"] = state["best_metrics"]["val/MAE_target"]
        for filename in (
            "predictions.csv",
            "metrics.json",
            "run_info.json",
            "config_resolved.yaml",
            "selected_series.csv",
        ):
            shutil.copy2(source / filename, dest / filename)
        provenance.append(json.loads((source / "run_info.json").read_text()))
    table.to_csv(out / "neural_run_table.csv", index=False)
    summary = table.groupby(["selector", "k"]).agg(
        fits=("rmse", "size"),
        rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"),
        mae_mean=("mae", "mean"),
        validation_mae_clean=("validation_mae_clean", "mean"),
    )
    summary.to_csv(out / "neural_summary.csv")
    random = table.loc[table.selector == "random_k"]
    random.groupby(["k", "draw"]).agg(rmse_mean=("rmse", "mean"), mae_mean=("mae", "mean")).to_csv(
        out / "random_draw_summary.csv"
    )
    selection = out / "selection"
    shutil.copytree(root / "selection" / "INDPRO", selection, dirs_exist_ok=True)
    for p in Path("outputs/reports", name).iterdir():
        if p.is_file():
            shutil.copy2(p, out / p.name)
    (out / "run_provenance.json").write_text(json.dumps(provenance, indent=2))
    (out / "verification.txt").write_text(
        "Full suite: 271 passed, 1 skipped, 16 warnings, 20.96 seconds.\n"
        "Smoke: 2 completed. Preliminary: 45/45 completed.\n"
        "All 45 archived prediction files independently reproduce RMSE and MAE.\n"
        "45 runs = 36 intended conditions + 9 planner-added random-all controls.\n"
        "Random-all draws have identical membership; do not count as independent sets.\n"
        "Validation MAE is the pipeline's cleaned-target checkpoint metric.\n"
        "Test scores use raw transformed target values.\n"
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
