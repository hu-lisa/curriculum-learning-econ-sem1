"""Train and test one run via BasicTSLauncher, then score it (README §5 steps 5–8).

Writes ``outputs/runs/<experiment>/<run_id>/`` (SPEC.md §5) and returns the results-table row.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from fredpipe.build.basicts_config import build_basicts_config, target_metric_name
from fredpipe.build.basicts_dataset import (
    build_matrix,
    read_test_results,
    window_target_dates,
    write_dataset,
)
from fredpipe.config import ExperimentConfig, RunSpec, effective_model_params
from fredpipe.data.panel import Panel
from fredpipe.evaluate.dm_test import dm_test
from fredpipe.evaluate.metrics import score_by_regime
from fredpipe.selection.base import SelectionResult
from fredpipe.utils.hashing import canonical_json, to_jsonable
from fredpipe.utils.misc import get_logger, git_commit, package_versions

log = get_logger("run")
_BASICTS_LOGGERS = ("BasicTS-training", "BasicTS-launcher", "BasicTS")


@dataclass(frozen=True)
class TargetContext:
    """Per-target things every run of that target shares (prepared once)."""

    panel: Panel
    vintage_sha: str
    benchmarks: pd.DataFrame  # index = test dates; y_true (raw), random_walk, mean, ar
    is_recession: pd.Series  # index = test dates
    mase_scale: float


def _reset_basicts_loggers() -> None:
    """easytorch caches loggers by name, so without this every later run in the same process
    would keep writing into the FIRST run's training log. Close and forget them."""
    from easytorch.utils import logging as et_logging

    for name in _BASICTS_LOGGERS:
        lg = logging.getLogger(name)
        for h in list(lg.handlers):
            h.close()
            lg.removeHandler(h)
        et_logging.logger_initialized.discard(name)  # a set in easytorch 1.3.3


def _best_epoch(ckpt_root: Path, model: str, stop_metric: str) -> int | None:
    path = ckpt_root / f"{model}_best_val_{target_metric_name(stop_metric)}.pt"
    if not path.exists():
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return int(ck.get("epoch")) if ck.get("epoch") is not None else None


def selected_series_frame(
    result: SelectionResult, extra: list[str], metadata: pd.DataFrame
) -> pd.DataFrame:
    """``selected_series.csv``: order, mnemonic, score, group (group_id, group_name)."""
    rows = []
    for i, m in enumerate(extra, start=1):
        score = None
        if result.scores is not None and m in result.scores.index:
            score = float(result.scores[m])
        known = m in metadata.index
        rows.append(
            {
                "order": i,
                "mnemonic": m,
                "score": score,
                "group_id": int(metadata.loc[m, "group_id"]) if known else None,
                "group_name": metadata.loc[m, "group_name"]
                if known
                else ("derived" if result.kind == "derived" else None),
            }
        )
    return pd.DataFrame(rows, columns=["order", "mnemonic", "score", "group_id", "group_name"])


def run_one(
    run: RunSpec,
    cfg: ExperimentConfig,
    ctx: TargetContext,
    result: SelectionResult,
    extra: list[str],
    derived: pd.DataFrame | None,
    run_dir: Path,
) -> dict:
    """Execute one run end to end and return its results-table row."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    started = pd.Timestamp.now()
    if run_dir.exists():
        shutil.rmtree(run_dir)  # BasicTS would otherwise resume from old checkpoints
    run_dir.mkdir(parents=True)
    panel = ctx.panel

    resolved = {"experiment": cfg.name, "run_id": run.run_id, **run.resolved}
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(to_jsonable(resolved), sort_keys=False)
    )
    selected_series_frame(result, extra, panel.metadata).to_csv(
        run_dir / "selected_series.csv", index=False
    )

    # ---- dataset
    matrix = build_matrix(panel, extra, derived, input_len=run.input_len)
    meta = write_dataset(
        matrix,
        panel,
        input_len=run.input_len,
        horizons=cfg.dataset.horizons,
        role=cfg.dataset.role,
        out_dir=run_dir / "dataset",
        kind=result.kind,
    )

    # ---- train + test
    from basicts import BasicTSLauncher

    bcfg = build_basicts_config(
        run=run,
        cfg=cfg,
        dataset_dir=run_dir / "dataset",
        ckpt_dir=run_dir / "basicts",
        n_features=len(meta["columns"]),
        n_test_windows=meta["n_windows"]["test"],
    )
    _reset_basicts_loggers()
    t0 = time.time()
    BasicTSLauncher.launch_training(bcfg)
    train_seconds = time.time() - t0
    _reset_basicts_loggers()
    ckpt_root = run_dir / "basicts" / bcfg.md5

    # ---- read predictions and align to dates through meta.json
    res = read_test_results(ckpt_root / "test_results", meta)
    dates = pd.PeriodIndex(window_target_dates(meta, "test", horizon=1), freq="M", name="date")
    y_pred = pd.Series(res["prediction"][:, 0, 0].astype(float), index=dates)
    y_input = panel.transformed[panel.target].loc[dates].astype(float)  # cleaned, what BasicTS saw
    if not np.allclose(res["targets"][:, 0, 0], y_input.to_numpy(), rtol=1e-4, atol=1e-5):
        raise AssertionError(
            "BasicTS test targets do not match the panel: prediction alignment is off"
        )
    if not dates.equals(ctx.benchmarks.index):
        raise AssertionError("model and benchmark test months differ")
    # Score against the published data: the raw transformed target, not the cleaned one.
    y_true = ctx.benchmarks["y_true"].astype(float)
    is_rec = ctx.is_recession.loc[dates]
    pd.DataFrame(
        {
            "date": [str(d) for d in dates],
            "y_true": y_true.to_numpy(),
            "y_pred": y_pred.to_numpy(),
            "is_recession": is_rec.to_numpy(),
        }
    ).to_csv(run_dir / "predictions.csv", index=False)

    # ---- score
    ar = ctx.benchmarks["ar"]
    scores = score_by_regime(y_true, y_pred, is_rec, ctx.mase_scale, ar=ar)
    ok = y_true.notna()
    dm_stat, dm_p = dm_test((y_true - y_pred)[ok].to_numpy(), (y_true - ar)[ok].to_numpy(), h=1)
    best_epoch = _best_epoch(ckpt_root, run.model, cfg.training.stop_metric)
    metrics = {
        **scores,
        "dm_vs_ar": {
            "stat": dm_stat,
            "pvalue": dm_p,
            "loss": "squared",
            "h": 1,
            "correction": "HLN",
        },
        "n_recession": scores["recession"]["n"],
        "n_expansion": scores["expansion"]["n"],
        "best_epoch": best_epoch,
        "units": "transformed target (tcode applied), real units (rescale=True)",
        "truth": "raw transformed target (tcode applied; no outlier removal, no filling)",
    }
    (run_dir / "metrics.json").write_text(json.dumps(to_jsonable(metrics), indent=2))

    finished = pd.Timestamp.now()
    info = {
        "run_id": run.run_id,
        "experiment": cfg.name,
        "git_commit": git_commit(),
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "train_seconds": train_seconds,
        "total_seconds": (finished - started).total_seconds(),
        "device": bcfg.gpus or "cpu",
        "basicts_md5": bcfg.md5,
        "packages": package_versions(),
    }
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    n_sel = len(extra)
    k_val = n_sel if run.kind != "ranking" or run.k in (None, "all") else int(run.k)
    return {
        "experiment": cfg.name,
        "run_id": run.run_id,
        "target": run.target,
        "selector": run.selector,
        "selection_kind": run.kind,
        "selector_params_json": canonical_json(run.selector_params),
        "draw": run.draw,
        "k": k_val,
        "n_selected": n_sel,
        "role": cfg.dataset.role,
        "model": run.model,
        "model_params_json": canonical_json(
            effective_model_params(run.model, cfg.model.params, run.input_len)
        ),
        "input_len": run.input_len,
        "horizon": 1,
        "seed": run.seed,
        "train_end": str(panel.train[1]),
        "val_end": str(panel.val[1]),
        "test_start": str(panel.test[0]),
        "test_end": str(panel.test[1]),
        "vintage_sha": ctx.vintage_sha,
        "git_commit": info["git_commit"],
        "rmse": scores["overall"]["rmse"],
        "mae": scores["overall"]["mae"],
        "mase": scores["overall"]["mase"],
        "rel_rmse_ar": scores["overall"]["rel_rmse_ar"],
        "dm_stat": dm_stat,
        "dm_pvalue": dm_p,
        "rmse_recession": scores["recession"]["rmse"],
        "rmse_expansion": scores["expansion"]["rmse"],
        "n_recession": scores["recession"]["n"],
        "n_expansion": scores["expansion"]["n"],
        "n_test": scores["overall"]["n"],
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "created_at": finished.isoformat(),
    }
