"""Run the paper's linear boosting reference using the team's data and evaluation.

Usage: python scripts/boosting_reference.py configs/experiments/boosting_indpro_preliminary.yaml
This reference does not train a neural model. The same selector's ranking is
separately evaluated by scripts/run.py with the shared BasicTS training loop.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import pandas as pd

from fredpipe.config import load_config
from fredpipe.data.load import load_metadata, load_recessions, load_vintage, recession_indicator
from fredpipe.data.panel import build_panel
from fredpipe.evaluate.benchmarks import benchmark_forecasts
from fredpipe.evaluate.dm_test import dm_test
from fredpipe.evaluate.metrics import mase_scale, score_by_regime
from fredpipe.selection import make_selection_input
from fredpipe.selection.boosting import BoostingSelector
from fredpipe.selection.boosting.core import lagged_design
from fredpipe.utils.hashing import to_jsonable
from fredpipe.utils.misc import git_commit, package_versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", default="outputs/analysis/boosting/linear_reference")
    args = parser.parse_args()
    cfg = load_config(args.config)
    vintage = load_vintage(cfg.data.vintage_path)
    target = cfg.data.targets[0]
    panel, manifest = build_panel(
        vintage, load_metadata(cfg.data.metadata_path), cfg.data, cfg.cleaning, target
    )
    inp = make_selection_input(panel)
    selector = BoostingSelector(**cfg.selection.params_for("boosting"))
    result = selector.select(inp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selector.save_artifacts(inp, result, out)
    x, _, features = lagged_design(
        panel.transformed, target, inp.candidates, selector.params["lags"]
    )
    if features != selector.features_:
        raise AssertionError("linear reference feature order changed")
    prediction = pd.Series(selector.fit_.predict(x.to_numpy()), index=x.index)
    recessions = load_recessions(cfg.data.recessions_path)
    scale = mase_scale(inp.transformed[target].to_numpy())
    all_scores = {}
    for split_name, dates in (("validation", panel.val), ("test", panel.test)):
        bench, ar_fit = benchmark_forecasts(
            panel.transformed[target],
            panel.train,
            dates,
            cfg.evaluation.ar_order,
            truth=panel.target_raw,
        )
        pred = prediction.reindex(bench.index)
        if pred.isna().any():
            raise AssertionError("missing linear boosting predictions")
        rec = recession_indicator(bench.index, recessions)
        frame = bench.copy()
        frame["boosting_linear"] = pred
        frame["is_recession"] = rec
        frame.to_csv(out / f"{split_name}_predictions.csv", index_label="date")
        scores = {}
        for method in ("boosting_linear", "ar", "mean", "random_walk"):
            metrics = score_by_regime(bench.y_true, frame[method], rec, scale, ar=bench.ar)
            ok = bench.y_true.notna()
            statistic, pvalue = dm_test(
                (bench.y_true - frame[method])[ok].to_numpy(),
                (bench.y_true - bench.ar)[ok].to_numpy(),
            )
            scores[method] = {**metrics, "dm_vs_ar": {"stat": statistic, "pvalue": pvalue}}
        all_scores[split_name] = {"ar_order": ar_fit.p, "methods": scores}
    ranking = pd.DataFrame({"series": result.selected})
    ranking["sse_reduction"] = ranking.series.map(result.scores)
    ranking = ranking.join(panel.metadata[["description", "group_name"]], on="series")
    ranking.to_csv(out / "ranking.csv", index=False)
    record = {
        "experiment": cfg.name,
        "paper_doi": "10.1016/j.econlet.2011.05.040",
        "manifest": manifest,
        "selector": result.to_dict(),
        "scores": all_scores,
        "git_commit": git_commit(),
        "packages": package_versions(),
        "platform": platform.platform(),
        "deviations_from_paper": [
            "November 2026 FRED-MD vintage and team transformations/cleaning",
            "fixed training through 2004; validation 2005-2014; test 2015-2024",
            "one-month horizon, 12 lags, expanding-window internal CV, maximum 200 updates",
            "no recursive coefficient refits during outer validation or test",
            "SSE-gain ranking by series is an adaptation for the shared neural pipeline",
        ],
    }
    (out / "reference_results.json").write_text(json.dumps(to_jsonable(record), indent=2))
    print(
        json.dumps(
            {
                "selected_steps": result.diagnostics["selected_steps"],
                "active_series": result.diagnostics["n_active_auxiliary_series"],
                "test": all_scores["test"],
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
