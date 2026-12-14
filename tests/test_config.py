"""Config: merge over defaults, unknown keys, validation, sweep expansion, run ids (SPEC.md §2.3, §4)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fredpipe.config import (
    ConfigError,
    config_from_dict,
    expand_runs,
    load_config,
    needs_selection_sizes,
    ratios_to_dates,
    run_table,
)

REPO = Path(__file__).resolve().parents[1]


def _exp(**over) -> dict:
    base = {
        "name": "t",
        "selection": {"selector": ["toy_rank"], "cutoff": {"type": "top_k", "k": [0, 2, "all"]}},
        "seeds": [0, 1],
    }
    for k, v in over.items():
        base[k] = v
    return base


def test_defaults_merge_and_types():
    cfg = config_from_dict(_exp())
    assert cfg.data.targets == ["INDPRO"]
    assert cfg.data.train_end == pd.Period("2004-12", "M")
    assert cfg.training.epochs == 300  # from defaults
    assert cfg.selection.cutoff.k == [0, 2, "all"]
    assert cfg.model.name == ["auto"]


def test_every_default_has_a_comment():
    for i, line in enumerate((REPO / "configs" / "defaults.yaml").read_text().splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        is_section_header = s.endswith(":")  # e.g. "data:" (its children carry the comments)
        assert is_section_header or "#" in line, f"defaults.yaml line {i} has no comment: {line}"


def test_unknown_top_level_and_nested_keys_fail():
    with pytest.raises(ConfigError, match="unknown config key 'trainng'"):
        config_from_dict(_exp(trainng={"epochs": 1}))
    with pytest.raises(ConfigError, match="unknown config key 'training.epoch'"):
        config_from_dict(_exp(training={"epoch": 1}))
    with pytest.raises(ConfigError, match=r"selection.params.dtw.windw"):
        e = _exp()
        e["selection"]["params"] = {"dtw": {"windw": 3}}
        config_from_dict(e)
    with pytest.raises(ConfigError, match="no selector registered"):
        e = _exp()
        e["selection"]["params"] = {"nosuch": {}}
        config_from_dict(e)
    with pytest.raises(ConfigError, match="model.params.hidden"):
        config_from_dict(_exp(model={"name": "DLinear", "params": {"hidden": 3}}))


def test_dates_must_be_ordered():
    with pytest.raises(ConfigError, match="start < train_end"):
        config_from_dict(_exp(data={"train_end": "2016-01"}))


def test_split_ratios_convert_to_dates():
    te, ve = ratios_to_dates(
        pd.Period("2000-01", "M"), pd.Period("2009-12", "M"), [0.7, 0.15, 0.15]
    )
    assert (te, ve) == (pd.Period("2006-12", "M"), pd.Period("2008-06", "M"))
    cfg = config_from_dict(
        _exp(data={"start": "2000-01", "end": "2009-12", "split_ratios": [0.7, 0.15, 0.15]})
    )
    assert cfg.data.train_end == te and cfg.data.val_end == ve


@pytest.mark.parametrize("k", [-1, 1.5, "most", True])
def test_illegal_k(k):
    e = _exp()
    e["selection"]["cutoff"]["k"] = [0, k]
    with pytest.raises(ConfigError, match="cutoff.k"):
        config_from_dict(e)


def test_unknown_selector_fails():
    with pytest.raises(ConfigError, match="unknown selector"):
        config_from_dict(_exp(selection={"selector": "nope"}))


def test_role_model_compatibility():
    with pytest.raises(ConfigError, match="individual=False"):
        config_from_dict(_exp(model={"name": "DLinear", "params": {"individual": True}}))
    # covariates may use individual weights
    config_from_dict(
        _exp(
            model={"name": "DLinear", "params": {"individual": True}},
            dataset={"role": "covariates"},
        )
    )
    with pytest.raises(ConfigError, match="patch_len"):
        config_from_dict(
            _exp(
                model={"name": "TimeXer", "params": {"patch_len": 24}},
                dataset={"role": "covariates"},
            )
        )
    with pytest.raises(ConfigError, match="has a model"):
        config_from_dict(_exp(model={"name": "NotAModel"}))
    with pytest.raises(ConfigError, match="horizons"):
        config_from_dict(_exp(dataset={"horizons": [1, 3]}))


def test_sweep_expansion_counts_and_order():
    e = _exp(data={"targets": ["INDPRO", "PAYEMS"]}, dataset={"input_len": [6, 12]})
    e["selection"]["selector"] = ["toy_rank", "toy_random", "example_pc1"]
    cfg = config_from_dict(e)
    runs = expand_runs(cfg, "a" * 64, "b" * 64)
    # per target: shared k=0 (target_only) 2L*2s=4; toy_rank k in {2, all}: 2k*2L*2s=8;
    # toy_random 3 draws*2k*2L*2s=24; example_pc1 2L*2s=4
    assert len(runs) == 2 * (4 + 8 + 24 + 4)
    t = run_table(runs)
    assert list(t.columns[:3]) == ["run_id", "target", "selector"]
    der = t[t.selector == "example_pc1"]
    assert der["k"].isna().all() and (der["note"] == "cutoff ignored (derived)").all()
    assert sorted(t[t.selector == "toy_random"]["draw"].unique()) == [0, 1, 2]


def test_run_id_format_and_stability():
    cfg = config_from_dict(_exp())
    r1 = expand_runs(cfg, "a" * 64, "b" * 64)
    r2 = expand_runs(cfg, "a" * 64, "b" * 64)
    assert [r.run_id for r in r1] == [r.run_id for r in r2]
    pat = re.compile(
        r"^INDPRO__(toy_rank__k(2|all)|target_only__ksub)__DLinear__L12__s[01]__[0-9a-f]{8}$"
    )
    assert all(pat.match(r.run_id) for r in r1), [r.run_id for r in r1]
    # the data checksum is part of the hash
    r3 = expand_runs(cfg, "c" * 64, "b" * 64)
    assert r1[0].run_id != r3[0].run_id
    # any resolved setting changes the hash
    cfg2 = config_from_dict(_exp(training={"lr": 0.01}))
    assert expand_runs(cfg2, "a" * 64, "b" * 64)[0].run_id != r1[0].run_id
    # the experiment name does not (same run in two experiments is the same run)
    cfg3 = config_from_dict(_exp(name="other"))
    assert expand_runs(cfg3, "a" * 64, "b" * 64)[0].run_id == r1[0].run_id


def test_draw_in_run_id():
    e = _exp()
    e["selection"]["selector"] = ["toy_random"]
    e["selection"]["params"] = {"toy_random": {"n_draws": 2}}
    runs = expand_runs(config_from_dict(e), "a" * 64, "b" * 64)
    runs = [r for r in runs if r.selector == "toy_random"]
    assert {r.run_id.split("__")[1] for r in runs} == {"toy_random-d0", "toy_random-d1"}
    assert {r.selection_seed for r in runs} == {0, 1}


def test_k0_runs_once_per_target_for_all_ranking_selectors():
    e = _exp(data={"targets": ["INDPRO", "PAYEMS"]})
    e["selection"]["selector"] = ["toy_rank", "toy_random", "same_group"]
    t = run_table(expand_runs(config_from_dict(e), "a" * 64, "b" * 64))
    k0 = t[t["k"].astype(str) == "0"]
    assert k0.empty  # no ranking selector runs k=0 itself
    shared = t[t.selector == "target_only"]
    assert len(shared) == 2 * 2  # targets x seeds, NOT x ranking selectors x draws
    assert set(t[t.selector == "toy_rank"]["k"]) == {2, "all"}
    # listing target_only explicitly does not duplicate it
    e["selection"]["selector"] = ["target_only", "toy_rank"]
    t2 = run_table(expand_runs(config_from_dict(e), "a" * 64, "b" * 64))
    assert (t2.selector == "target_only").sum() == 4
    # no k=0 in the sweep: nothing is added
    e["selection"] = {"selector": ["toy_rank"], "cutoff": {"type": "top_k", "k": [2]}}
    t3 = run_table(expand_runs(config_from_dict(e), "a" * 64, "b" * 64))
    assert set(t3.selector) == {"toy_rank"}


def test_random_k_also_runs_at_each_subset_and_derived_size():
    e = _exp()
    e["selection"]["selector"] = ["random_k", "toy_rank", "same_group"]
    e["selection"]["params"] = {"random_k": {"n_draws": 2}}
    cfg = config_from_dict(e)
    assert needs_selection_sizes(cfg)
    t = run_table(expand_runs(cfg, "a" * 64, "b" * 64, selection_sizes={"INDPRO": [0, 2, 7]}))
    rk = t[t.selector == "random_k"]
    assert list(rk[(rk.draw == 0) & (rk.seed == 0)]["k"]) == [2, 7, "all"]  # 0 shared, 2 swept
    assert (rk[rk["k"].astype(str) == "7"]["note"] == "random-k at a subset/derived size").all()
    assert set(t[t.selector == "toy_rank"]["k"]) == {2, "all"}  # only random_k gets sizes
    e["selection"]["selector"] = ["random_k", "toy_rank", "example_pc1"]  # derived counts too
    assert needs_selection_sizes(config_from_dict(e))
    e["selection"]["selector"] = ["random_k", "toy_rank"]
    assert not needs_selection_sizes(config_from_dict(e))


def test_random_k_at_the_whole_pool_size_is_k_all_not_a_duplicate():
    """The ``all`` selector's size is the whole pool, reported as "all" by stages.selection_sizes:
    it must map onto random-k's k=all (one run, not an extra numeric k with the same columns)."""
    e = _exp()
    e["selection"]["selector"] = ["random_k", "toy_rank", "all"]
    e["selection"]["params"] = {"random_k": {"n_draws": 1}}
    t = run_table(
        expand_runs(config_from_dict(e), "a" * 64, "b" * 64, selection_sizes={"INDPRO": [2, "all"]})
    )
    rk = t[(t.selector == "random_k") & (t.seed == 0)]
    assert list(rk["k"]) == [2, "all"]  # "all" swept already: no duplicate
    e["selection"]["cutoff"]["k"] = [0, 1]
    t = run_table(
        expand_runs(config_from_dict(e), "a" * 64, "b" * 64, selection_sizes={"INDPRO": [2, "all"]})
    )
    rk = t[(t.selector == "random_k") & (t.seed == 0)]
    assert list(rk["k"]) == [1, 2, "all"]  # not swept: added at the subset size
    assert (rk[rk["k"].astype(str) == "all"]["note"] == "random-k at a subset/derived size").all()


def test_editing_a_selector_gives_its_runs_new_ids(monkeypatch):
    """Finished runs are skipped by run id, so a selector's code must be part of the id:
    otherwise its old results would be reused after an edit."""
    import fredpipe.selection.cache as cache_mod

    e = _exp()
    e["selection"]["selector"] = ["toy_rank", "same_group"]
    cfg = config_from_dict(e)
    before = {r.run_id: r.selector for r in expand_runs(cfg, "a" * 64, "b" * 64)}
    real = cache_mod.selector_source_hash
    monkeypatch.setattr(
        cache_mod,
        "selector_source_hash",
        lambda cls: "edited" if cls.name == "toy_rank" else real(cls),
    )
    after = {r.run_id: r.selector for r in expand_runs(cfg, "a" * 64, "b" * 64)}
    changed = {sel for rid, sel in after.items() if rid not in before}
    assert changed == {"toy_rank"}  # only the edited selector's runs get new ids


@pytest.mark.parametrize("name", ["smoke_test", "dtw_indpro_k_sweep"])
def test_shipped_experiment_yamls_load(name):
    path = REPO / "configs" / "experiments" / f"{name}.yaml"
    cfg = load_config(path)
    assert cfg.name == name
    assert yaml.safe_load(path.read_text())["name"] == name


def test_stop_metric_default_validation_and_run_identity():
    """training.stop_metric: mae (default) | mse. The default stays out of the run identity, so
    configs written before the setting keep their run ids; mse gives new ids."""
    from fredpipe.build.basicts_config import target_metric_name

    cfg = config_from_dict(_exp())
    assert cfg.training.stop_metric == "mae" and target_metric_name("mae") == "MAE_target"
    run = expand_runs(cfg, "a" * 64, "b" * 64)[0]
    assert "stop_metric" not in run.resolved["training"]
    e = _exp(training={"stop_metric": "mse"})
    cfg_mse = config_from_dict(e)
    assert cfg_mse.training.stop_metric == "mse" and target_metric_name("mse") == "MSE_target"
    run_mse = expand_runs(cfg_mse, "a" * 64, "b" * 64)[0]
    assert run_mse.resolved["training"]["stop_metric"] == "mse"
    assert run_mse.run_id != run.run_id
    with pytest.raises(ConfigError, match="stop_metric must be mae or mse"):
        config_from_dict(_exp(training={"stop_metric": "rmse"}))
