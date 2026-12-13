"""Execute an expanded plan: data prep → benchmarks → selection (cached) → runs → results.

Called by :func:`fredpipe.pipeline.run_experiment`. Shared code only: selectors are reached
through the registry and :func:`make_selection_input`.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import warnings
from pathlib import Path

import pandas as pd

from fredpipe.build.basicts_dataset import extra_columns
from fredpipe.config import ExperimentConfig, RunSpec
from fredpipe.data.load import load_metadata, load_recessions, load_vintage, recession_indicator
from fredpipe.data.panel import Panel, build_panel, save_prepared
from fredpipe.evaluate.benchmarks import benchmark_forecasts
from fredpipe.evaluate.dm_test import dm_test
from fredpipe.evaluate.metrics import mase_scale, score_by_regime
from fredpipe.evaluate.results_table import append_results
from fredpipe.selection import get_selector, make_selection_input
from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult, validate_result
from fredpipe.selection.cache import SelectionCache, selection_cache_key
from fredpipe.selection.group_report import group_report
from fredpipe.train.run_one import TargetContext, run_one
from fredpipe.utils.hashing import to_jsonable
from fredpipe.utils.misc import get_logger

log = get_logger("stages")


# ------------------------------------------------------------------ per target


def prepare_target(
    cfg: ExperimentConfig, target: str, vintage, metadata, recessions, exp_dir: Path
) -> TargetContext:
    """Build and save the panel (prepared/<target>/) and the benchmarks (benchmarks/<target>/)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel, manifest = build_panel(vintage, metadata, cfg.data, cfg.cleaning, target)
    manifest["warnings"] = sorted({str(w.message) for w in caught})
    for msg in manifest["warnings"]:
        log.warning("%s: %s", target, msg)
    if len(panel.dropped):
        log.info("%s: dropped %d series (see dropped_series.csv)", target, len(panel.dropped))
    save_prepared(panel, manifest, exp_dir / "prepared" / target)

    y = panel.transformed[target]
    bench, ar_fit = benchmark_forecasts(y, panel.train, panel.test, cfg.evaluation.ar_order)
    is_rec = (
        recession_indicator(bench.index, recessions)
        if cfg.evaluation.subperiods == "nber"
        else pd.Series(False, index=bench.index, name="is_recession")
    )
    scale = mase_scale(y.loc[panel.train[0] : panel.train[1]].to_numpy())
    bdir = exp_dir / "benchmarks" / target
    bdir.mkdir(parents=True, exist_ok=True)
    out = bench.reset_index()
    out["date"] = out["date"].astype(str)
    cols = ["date", "y_true", *cfg.evaluation.benchmarks]
    out[cols].to_csv(bdir / "predictions.csv", index=False)
    bm = {}
    for b in cfg.evaluation.benchmarks:
        s = score_by_regime(bench["y_true"], bench[b], is_rec, scale, ar=bench["ar"])
        e_b = (bench["y_true"] - bench[b]).to_numpy()
        e_ar = (bench["y_true"] - bench["ar"]).to_numpy()
        stat, p = dm_test(e_b, e_ar) if b != "ar" else (float("nan"), float("nan"))
        bm[b] = {**s, "dm_vs_ar": {"stat": stat, "pvalue": p}}
    bm["ar_fit"] = {
        "p": ar_fit.p,
        "intercept": ar_fit.intercept,
        "phi": ar_fit.phi.tolist(),
        "bic": ar_fit.bic,
    }
    bm["mase_scale"] = scale
    (bdir / "metrics.json").write_text(json.dumps(to_jsonable(bm), indent=2))
    return TargetContext(
        panel=panel,
        vintage_sha=vintage.sha256,
        benchmarks=bench,
        is_recession=is_rec,
        mase_scale=scale,
    )


# ------------------------------------------------------------------ selection


@dataclasses.dataclass
class SelectionOutcome:
    """A selector's result plus the fitted selector (needed for derived transforms)."""

    result: SelectionResult
    selector: BaseSelector
    inp: SelectionInput
    from_cache: bool


def run_selection(
    cfg: ExperimentConfig,
    run: RunSpec,
    ctx: TargetContext,
    cache: SelectionCache,
    sel_dir: Path,
    refresh: bool = False,
) -> SelectionOutcome:
    """Run (or load from cache) one selector for one target and draw; write selection/<...>/.

    ``refresh=True`` (``--force``) ignores a cached result, recomputes it and overwrites the cache:
    the cache key does not include the selector's code, so an edited selector needs this.
    """
    panel = ctx.panel
    selector = get_selector(run.selector)(**run.selector_params)
    inp = make_selection_input(panel, seed=run.selection_seed)
    key = selection_cache_key(
        vintage_sha=ctx.vintage_sha,
        inp=inp,
        cleaning=dataclasses.asdict(cfg.cleaning),
        selector=selector,
        selection_seed=run.selection_seed,
    )
    hit = None if refresh else cache.load(key, selector.output_kind)
    if hit is not None:
        result, fitted = hit
        if fitted is not None:
            selector = fitted
        from_cache = True
        log.info("selection %s/%s: cache hit %s", run.target, run.selection_label, key[:12])
    else:
        log.info("selection %s/%s: computing", run.target, run.selection_label)
        result = selector.select(inp)
        from_cache = False
    validate_result(result, inp, selector)
    if not from_cache:
        cache.save(
            key,
            result,
            selector,
            meta={"target": run.target, "selector": run.selector, "draw": run.draw},
        )
    _write_selection_dir(cfg, run, panel, inp, result, selector, key, sel_dir, fresh=not from_cache)
    return SelectionOutcome(result=result, selector=selector, inp=inp, from_cache=from_cache)


def _write_selection_dir(
    cfg,
    run,
    panel: Panel,
    inp,
    result: SelectionResult,
    selector,
    key: str,
    sel_dir: Path,
    fresh: bool,
) -> None:
    sel_dir.mkdir(parents=True, exist_ok=True)
    old_key = None
    if (sel_dir / "diagnostics.json").exists():
        old_key = json.loads((sel_dir / "diagnostics.json").read_text()).get("cache_key")
    meta = panel.metadata
    rows = []
    for i, m in enumerate(result.selected, start=1):
        known = m in meta.index
        score = None
        if result.scores is not None and m in result.scores.index:
            score = float(result.scores[m])
        rows.append(
            {
                "kind": result.kind,
                "order": i if result.kind == "ranking" else None,
                "mnemonic": m,
                "score": score,
                "group_id": int(meta.loc[m, "group_id"]) if known else None,
                "group_name": meta.loc[m, "group_name"] if known else None,
            }
        )
    pd.DataFrame(
        rows, columns=["kind", "order", "mnemonic", "score", "group_id", "group_name"]
    ).to_csv(sel_dir / "selection.csv", index=False)
    diag = {
        "selector": run.selector,
        "kind": result.kind,
        "params": run.selector_params,
        "draw": run.draw,
        "selection_seed": run.selection_seed,
        "cache_key": key,
        "train": [str(inp.train_start), str(inp.train_end)],
        "n_candidates": len(inp.candidates),
        "higher_is_better": result.higher_is_better,
        "clusters": result.clusters,
        "diagnostics": result.diagnostics,
    }
    (sel_dir / "diagnostics.json").write_text(
        json.dumps(to_jsonable(diag), indent=1, allow_nan=False)
    )
    if result.kind == "derived":
        d = selector.transform(panel.levels, panel.transformed).loc[: panel.train[1]]
        d = d.copy()
        d.insert(0, "date", [str(p) for p in d.index])
        d.reset_index(drop=True).to_parquet(sel_dir / "derived_train.parquet", index=False)
    else:
        ks = (
            [k for k in cfg.selection.cutoff.k if isinstance(k, int)]
            if result.kind == "ranking"
            else None
        )
        gr = group_report(result, meta, panel.target, inp.candidates, ks=ks)
        if gr is not None:
            gr.to_csv(sel_dir / "group_report.csv", index=False)
    # Artifacts are (re)written when the selection was recomputed or differs from the one on disk.
    art = sel_dir / "artifacts"
    if fresh or old_key != key or not art.exists():
        shutil.rmtree(art, ignore_errors=True)
        art.mkdir()
        selector.save_artifacts(inp, result, art)


# ------------------------------------------------------------------ driver


def execute(plan, summary, *, outputs_root: Path, only_prepare: bool, force: bool):
    """Run every stage of ``plan``; fills and returns ``summary`` (an ExperimentSummary)."""
    cfg: ExperimentConfig = plan.cfg
    exp_dir = summary.exp_dir
    vintage = load_vintage(cfg.data.vintage_path)
    if vintage.sha256 != plan.vintage_sha:
        raise RuntimeError("vintage changed while planning; re-run")
    metadata = load_metadata(cfg.data.metadata_path)
    recessions = load_recessions(cfg.data.recessions_path)

    contexts = {
        t: prepare_target(cfg, t, vintage, metadata, recessions, exp_dir) for t in cfg.data.targets
    }
    if only_prepare:
        log.info("--only-prepare: stopping after data prep and benchmarks")
        return summary

    cache = SelectionCache(outputs_root / "cache" / "selection")
    results_path = outputs_root / "results" / "results.parquet"
    outcomes: dict[tuple, SelectionOutcome] = {}
    derived_frames: dict[tuple, pd.DataFrame] = {}
    for i, run in enumerate(plan.runs, start=1):
        ctx = contexts[run.target]
        skey = (run.target, run.selection_label)
        if skey not in outcomes:
            sel_dir = exp_dir / "selection" / run.target / run.selection_label
            outcomes[skey] = run_selection(cfg, run, ctx, cache, sel_dir, refresh=force)
        out = outcomes[skey]
        run_dir = exp_dir / run.run_id
        if (run_dir / "metrics.json").exists() and not force:
            summary.skipped_existing.append(run.run_id)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            extra = extra_columns(out.result, cfg.selection.cutoff, run.k)
        if extra is None:
            log.warning(
                "[%d/%d] %s: skipped (k=%s longer than the ranking)",
                i,
                len(plan.runs),
                run.run_id,
                run.k,
            )
            summary.skipped_invalid.append(run.run_id)
            continue
        derived = None
        if out.result.kind == "derived":
            if skey not in derived_frames:
                derived_frames[skey] = out.selector.transform(
                    ctx.panel.levels, ctx.panel.transformed
                )
            derived = derived_frames[skey]
        log.info(
            "[%d/%d] %s: training (%d extra columns)", i, len(plan.runs), run.run_id, len(extra)
        )
        row = run_one(run, cfg, ctx, out.result, extra, derived, run_dir)
        append_results(results_path, [row])
        summary.completed.append(run.run_id)
        log.info(
            "[%d/%d] %s: rmse=%.5f rel_rmse_ar=%.3f",
            i,
            len(plan.runs),
            run.run_id,
            row["rmse"],
            row["rel_rmse_ar"],
        )
    return summary
