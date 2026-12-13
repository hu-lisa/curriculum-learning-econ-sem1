import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.build.basicts_dataset import build_matrix, extra_columns, write_dataset
from fredpipe.config import load_config
from fredpipe.data.load import load_metadata, load_vintage
from fredpipe.data.panel import build_panel
from fredpipe.pipeline import plan_experiment
from fredpipe.selection import make_selection_input
from fredpipe.selection.cache import SelectionCache
from fredpipe.selection.instance_space.geometry import training_map
from fredpipe.stages import compute_selection

CONFIG = Path("configs/experiments/instance_space_indpro_pilot.yaml")


def test_live_contract_and_artifacts(synth_vintage, tmp_path):
    cfg = load_config(CONFIG)
    cfg = replace(cfg, data=replace(cfg.data, vintage=str(synth_vintage)))
    vintage = load_vintage(cfg.data.vintage_path)
    panel, _ = build_panel(
        vintage, load_metadata(cfg.data.metadata_path), cfg.data, cfg.cleaning, "INDPRO"
    )
    inp = make_selection_input(panel)
    other = make_selection_input(panel, seed=19)
    assert training_map(inp) is training_map(other)

    cache = SelectionCache(tmp_path / "cache")
    plan = plan_experiment(cfg)
    for name in ("instance_near", "instance_coverage"):
        run = next(run for run in plan.runs if run.selector == name)
        kwargs = {
            "selector_name": run.selector,
            "selector_params": run.selector_params,
            "selection_seed": run.selection_seed,
            "draw": run.draw,
            "panel": panel,
            "vintage_sha": vintage.sha256,
            "cache": cache,
        }
        outcome, key = compute_selection(cfg, **kwargs)
        assert not outcome.from_cache
        result = outcome.result
        assert set(result.selected) == set(inp.candidates)
        other_result = outcome.selector.select(other)
        assert result.to_dict() == other_result.to_dict()
        assert result.diagnostics["block_months"] >= 120
        assert extra_columns(result, cfg.selection.cutoff, 3) == other_result.selected[:5][:3]
        if name == "instance_near":
            assert set(result.scores.index) == set(inp.candidates)
            assert np.isfinite(result.scores).all() and not result.higher_is_better
        else:
            assert result.scores is None
            gaps = [result.diagnostics["marginal_distances"][s] for s in result.selected]
            assert np.all(np.diff(gaps) <= 1e-12)
        json.loads(result.to_json())

        restored, restored_key = compute_selection(cfg, **kwargs)
        assert restored.from_cache and restored_key == key
        assert restored.result.to_dict() == result.to_dict()
        dest = tmp_path / name
        restored.selector.save_artifacts(restored.inp, restored.result, dest)
        assert (dest / "map_groups.png").stat().st_size > 0

        members = extra_columns(restored.result, cfg.selection.cutoff, run.k)
        assert members == result.selected[:5]
        data_dir = dest / "dataset"
        meta = write_dataset(
            build_matrix(panel, members),
            panel,
            input_len=run.input_len,
            horizons=cfg.dataset.horizons,
            role=cfg.dataset.role,
            out_dir=data_dir,
            kind=restored.result.kind,
        )
        assert meta["columns"] == [inp.target, *members]
        expected = inp.transformed[meta["columns"]].to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(np.load(data_dir / "train_data.npy"), expected)

    for name in ("coordinates", "features"):
        near = tmp_path / "instance_near" / f"{name}.csv"
        coverage = tmp_path / "instance_coverage" / f"{name}.csv"
        pd.testing.assert_frame_equal(pd.read_csv(near), pd.read_csv(coverage))


def test_scientific_plan():
    cfg = load_config(CONFIG)
    plan = plan_experiment(cfg, require_data=True)
    assert len(plan.runs) == len({run.run_id for run in plan.runs}) == 120
    assert plan.table.groupby("selector").size().to_dict() == {
        "target_only": 5,
        "instance_near": 5,
        "instance_coverage": 5,
        "correlation": 5,
        "random_k": 100,
    }
    for run in plan.runs:
        assert (run.model, run.target, run.input_len) == ("DLinear", "INDPRO", 12)
        assert run.resolved["dataset"]["role"] == "pooled"
        assert run.resolved["dataset"]["horizons"] == [1]
        assert run.selection_seed == (0 if run.draw is None else run.draw)
        assert run.k == (None if run.selector == "target_only" else 5)
    expected = {(draw, seed) for draw in range(20) for seed in range(5)}
    assert {(r.draw, r.seed) for r in plan.runs if r.selector == "random_k"} == expected
    for name in ("target_only", "instance_near", "instance_coverage", "correlation"):
        assert {(r.draw, r.seed) for r in plan.runs if r.selector == name} == {
            (None, seed) for seed in range(5)
        }
