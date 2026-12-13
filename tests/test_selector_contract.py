"""Selector contract (SPEC.md §6), parametrised over EVERY registered selector.

New selectors are picked up automatically: drop a module into src/fredpipe/selection/ and run
pytest. Checks depend on the output kind (ranking / subset / derived).
"""

from __future__ import annotations

import dataclasses
import json
import sys

import numpy as np
import pandas as pd
import pytest

from fredpipe.config import CandidatesConfig, CleaningConfig, CutoffConfig, DataConfig
from fredpipe.data.load import load_metadata, load_vintage
from fredpipe.data.panel import Panel, build_panel
from fredpipe.selection import get_selector, list_selectors, make_selection_input
from fredpipe.selection.base import SelectionResult, ranking_from_scores, validate_result
from fredpipe.selection.cache import (
    SelectionCache,
    selection_cache_key,
    selector_source_files,
)
from fredpipe.selection.cutoff import apply_cutoff
from fredpipe.selection.group_report import group_report

INPUT_LEN = 12
ALL_SELECTORS = list_selectors()
P = lambda s: pd.Period(s, "M")  # noqa: E731


@pytest.fixture(scope="module")
def panel(synth_vintage) -> Panel:
    cfg = DataConfig(
        vintage=str(synth_vintage),
        metadata="data/metadata/fredmd_series.csv",
        recessions="data/metadata/nber_recessions.csv",
        targets=["INDPRO"],
        candidates=CandidatesConfig(),
        start=P("1960-01"),
        end=P("2024-12"),
        train_end=P("2004-12"),
        val_end=P("2014-12"),
    )
    v = load_vintage(synth_vintage)
    p, _ = build_panel(v, load_metadata(cfg.metadata_path), cfg, CleaningConfig(), "INDPRO")
    assert 25 <= len(p.candidates) <= 35  # "about 30 series"
    return p


def _make(name: str):
    cls = get_selector(name)
    return cls(**cls.default_params)


def _run(name: str, panel: Panel, seed: int = 0):
    sel = _make(name)
    inp = make_selection_input(panel, seed=seed)
    return sel, inp, sel.select(inp)


def _scramble_after_train(panel: Panel, seed: int = 123) -> Panel:
    rng = np.random.default_rng(seed)
    after = panel.transformed.index > panel.train[1]

    def noise(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.loc[after] = rng.normal(size=(int(after.sum()), df.shape[1])) * 1e3
        return out

    return dataclasses.replace(
        panel, levels=noise(panel.levels), transformed=noise(panel.transformed)
    )


def test_builtin_selectors_are_registered():
    for name in ("target_only", "all", "random_k", "same_group", "correlation", "dtw"):
        assert name in ALL_SELECTORS
    assert get_selector("dtw").output_kind == "ranking"
    assert get_selector("example_pc1").output_kind == "derived"  # tests exercise every kind
    assert {get_selector(n).output_kind for n in ALL_SELECTORS} == {"ranking", "subset", "derived"}


@pytest.mark.parametrize("name", ALL_SELECTORS)
def test_contract(name, panel):
    sel, inp, res = _run(name, panel)
    # all kinds: valid kind matching the declaration, target never selected, finite scores,
    # JSON-serialisable; ranking/subset: only candidates, no duplicates; derived: no clashes
    validate_result(
        res, inp, sel, known_mnemonics=set(load_metadata("data/metadata/fredmd_series.csv").index)
    )
    assert inp.target not in inp.candidates
    json.loads(res.to_json())
    if res.kind in ("ranking", "subset"):
        assert set(res.selected) <= set(inp.candidates)
        assert len(res.selected) == len(set(res.selected))
    # round trip through the cache format
    back = SelectionResult.from_dict(json.loads(res.to_json()))
    assert back.selected == res.selected and back.kind == res.kind


@pytest.mark.parametrize("name", ALL_SELECTORS)
def test_leak(name, panel):
    """Replace every value after train_end with noise: the result must be identical."""
    _, _, a = _run(name, panel)
    _, inp_b, b = _run(name, _scramble_after_train(panel))
    assert inp_b.transformed.index.max() == panel.train[1]
    assert inp_b.levels.index.max() == panel.train[1]
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("name", ALL_SELECTORS)
def test_deterministic(name, panel):
    _, _, a = _run(name, panel, seed=7)
    _, _, b = _run(name, panel, seed=7)
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize(
    "name", [n for n in ALL_SELECTORS if get_selector(n).output_kind == "derived"]
)
def test_derived_transform(name, panel):
    sel, inp, res = _run(name, panel)
    out = sel.transform(panel.levels, panel.transformed)
    assert list(out.columns) == res.selected
    assert out.index.equals(panel.transformed.index)
    assert not out.iloc[INPUT_LEN:].isna().any().any()
    # causality: scrambling months after t leaves derived values at months <= t unchanged
    t = panel.transformed.index[len(panel.transformed) // 2]
    rng = np.random.default_rng(5)
    scr_t, scr_l = panel.transformed.copy(), panel.levels.copy()
    later = panel.transformed.index > t
    scr_t.loc[later] = rng.normal(size=(int(later.sum()), scr_t.shape[1]))
    scr_l.loc[later] = rng.normal(size=(int(later.sum()), scr_l.shape[1]))
    out2 = sel.transform(scr_l, scr_t)
    pd.testing.assert_frame_equal(out.loc[:t], out2.loc[:t])


def test_random_k_draws_differ_and_are_permutations(panel):
    _, inp, a = _run("random_k", panel, seed=0)
    _, _, b = _run("random_k", panel, seed=1)
    assert sorted(a.selected) == sorted(inp.candidates) and a.selected != b.selected


def test_ranking_from_scores_ties_alphabetical():
    s = pd.Series({"B": 1.0, "A": 1.0, "C": 0.5})
    assert ranking_from_scores(s, higher_is_better=True) == ["A", "B", "C"]
    assert ranking_from_scores(s, higher_is_better=False) == ["C", "A", "B"]


def test_cutoff_rankings_only():
    r = SelectionResult(
        kind="ranking",
        selected=["A", "B", "C"],
        scores=pd.Series({"A": 0.9, "B": 0.5, "C": 0.1}),
        higher_is_better=True,
    )
    top = CutoffConfig(type="top_k")
    assert apply_cutoff(r, top, 0) == []
    assert apply_cutoff(r, top, 2) == ["A", "B"]
    assert apply_cutoff(r, top, "all") == ["A", "B", "C"]
    with pytest.warns(UserWarning, match="longer than the ranking"):
        assert apply_cutoff(r, top, 5) is None
    assert apply_cutoff(r, CutoffConfig(type="score_threshold", value=0.3)) == ["A", "B"]
    assert apply_cutoff(r, CutoffConfig(type="module_default")) == ["A", "B", "C"]
    with pytest.raises(ValueError, match="rankings only"):
        apply_cutoff(SelectionResult(kind="subset", selected=["A"]), top, 1)


def test_group_report_ranking_and_subset(panel):
    meta = panel.metadata
    _, inp, rank = _run("correlation", panel)
    gr = group_report(rank, meta, inp.target, inp.candidates, ks=[5, 10])
    assert list(gr["k"]) == [5, 10, len(rank.selected)]
    gcols = [c for c in gr.columns if c.startswith("group_")]
    assert (gr[gcols].sum(axis=1) == gr["k"]).all()
    _, _, sub = _run("same_group", panel)
    gs = group_report(sub, meta, inp.target, inp.candidates)
    assert len(gs) == 1 and gs["share_target_group"].iloc[0] == 1.0
    assert 0 < gs["random_share_target_group"].iloc[0] < 1
    assert group_report(SelectionResult(kind="derived", selected=["X"]), meta, "INDPRO", []) is None


def test_cache_key_changes_when_selector_code_changes(tmp_path, panel, monkeypatch):
    """Editing a selector's source must invalidate its cached results (same name and params)."""
    import importlib.util

    src = tmp_path / "edited_selector.py"
    code = (
        "from fredpipe.selection.base import BaseSelector, SelectionResult\n"
        "class Edited(BaseSelector):\n"
        "    name = 'edited'\n"
        "    output_kind = 'subset'\n"
        "    def select(self, inp):\n"
        "        return SelectionResult(kind='subset', selected=inp.candidates[:2])\n"
    )

    def key() -> str:
        spec = importlib.util.spec_from_file_location("edited_selector", src)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "edited_selector", mod)  # as a normal import would
        spec.loader.exec_module(mod)
        return selection_cache_key(
            vintage_sha="v",
            inp=make_selection_input(panel),
            cleaning={},
            selector=mod.Edited(),
            selection_seed=0,
        )

    src.write_text(code)
    k1 = key()
    assert key() == k1  # stable while the code is unchanged
    src.write_text(code.replace("[:2]", "[:3]"))
    assert key() != k1


def test_selector_source_files_cover_a_selector_package():
    files = {p.name for p in selector_source_files(get_selector("dtw"))}
    assert {"selector.py", "core.py", "features.py"} <= files
    assert [p.name for p in selector_source_files(get_selector("correlation"))] == [
        "correlation.py"
    ]


def test_cache_roundtrip_including_derived(tmp_path, panel):
    cache = SelectionCache(tmp_path)
    sel, inp, res = _run("example_pc1", panel)
    cache.save("k1", res, sel, meta={})
    got = cache.load("k1", "derived")
    assert got is not None
    res2, sel2 = got
    assert res2.selected == res.selected
    pd.testing.assert_frame_equal(
        sel2.transform(panel.levels, panel.transformed),
        sel.transform(panel.levels, panel.transformed),
    )
    assert cache.load("missing", "ranking") is None
