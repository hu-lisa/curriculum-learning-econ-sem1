"""DTW experiment v1, Q1 (fredpipe.analysis.alignment / q1): statistics, permutations, symmetry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fredpipe.analysis import alignment as al
from fredpipe.analysis.stats import permutation_p
from fredpipe.data.load import load_metadata
from fredpipe.selection.base import SelectionInput

REPO = Path(__file__).resolve().parents[1]


def _points_distance(points: np.ndarray, names: list[str]) -> pd.DataFrame:
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    return pd.DataFrame(d, index=names, columns=names)


def _planted(n_groups: int = 4, size: int = 10, spread: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 10, (n_groups, 2))
    pts = np.concatenate([c + rng.normal(0, spread, (size, 2)) for c in centres])
    names = [f"S{i:02d}" for i in range(n_groups * size)]
    labels = pd.Series(np.repeat(np.arange(1, n_groups + 1), size), index=names)
    return _points_distance(pts, names), labels


def _row(t: pd.DataFrame, stat: str, k=None, group="all") -> pd.Series:
    sel = (t.statistic == stat) & (t.group == group)
    if k is not None:
        sel &= t["k"] == k
    (i,) = np.flatnonzero(sel.to_numpy())
    return t.iloc[i]


def test_planted_groups_give_enrichment_near_one_and_small_p():
    d, labels = _planted()
    t = al.alignment_tests(d, labels, [3, 5], n_perm=999, seed=1)
    for k in (3, 5):
        r = _row(t, "own_group_share", k)
        assert r.observed == pytest.approx(1.0)
        assert r.p_value < 0.01
        assert r.perm_mean == pytest.approx(9 / 39, abs=0.02)  # (n_g - 1) / (n - 1)
        assert r.random_share == pytest.approx(9 / 39)
        for g in (1, 2, 3, 4):
            assert _row(t, "own_group_share", k, g).observed == pytest.approx(1.0)
    assert _row(t, "nn_agreement", 1).observed == pytest.approx(1.0)
    assert _row(t, "nn_agreement", 1).p_value < 0.01
    ratio = _row(t, "within_between_ratio")
    assert ratio.observed < 0.05 and ratio.p_value < 0.01 and ratio.alternative == "less"
    assert ratio.perm_mean == pytest.approx(1.0, abs=0.1)


def test_random_labels_give_roughly_uniform_p_values():
    """Loose check: no structure → p-values spread over (0, 1), not piled up near 0."""
    ps = {"own_group_share": [], "within_between_ratio": [], "nn_agreement": []}
    for seed in range(24):
        rng = np.random.default_rng(100 + seed)
        names = [f"S{i:02d}" for i in range(40)]
        d = _points_distance(rng.normal(0, 1, (40, 2)), names)
        labels = pd.Series(rng.permutation(np.repeat([1, 2, 3, 4], 10)), index=names)
        t = al.alignment_tests(d, labels, [5], n_perm=199, seed=seed)
        for stat in ps:
            ps[stat].append(_row(t, stat, 5 if stat == "own_group_share" else None).p_value)
    for stat, p in ps.items():
        p = np.array(p)
        assert 0.25 < p.mean() < 0.75, (stat, p.mean())
        assert (p < 0.05).mean() <= 0.25, (stat, p)


def test_permutations_keep_group_sizes_and_are_reproducible():
    d, labels = _planted(seed=3)
    a = al.alignment_tests(d, labels, [5], n_perm=50, seed=7)
    b = al.alignment_tests(d, labels, [5], n_perm=50, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.loc[a.group != "all", "n_series"]) == {10}


def test_permutation_p_counts_ties_and_direction():
    null = np.array([0.1, 0.2, 0.3, 0.3])
    assert permutation_p(0.3, null) == pytest.approx(3 / 5)  # 2 ties + itself
    assert permutation_p(0.3, null, larger_is_extreme=False) == pytest.approx(5 / 5)
    assert permutation_p(0.05, null, larger_is_extreme=False) == pytest.approx(1 / 5)


def test_nn_table_cross_pairs_and_indicator_overlap():
    names = ["A", "B", "C", "D"]
    pts = np.array([[0.0, 0], [0.1, 0], [5, 0], [5.3, 0]])
    d = _points_distance(pts, names)
    meta = pd.DataFrame(
        {"group_id": [1, 2, 2, 2], "description": ["a", "b", "c", "d"], "tcode": [5, 5, 2, 1]},
        index=names,
    )
    counts, shares = al.nn_group_table(d, meta["group_id"])
    assert counts.loc[1, 2] == 1 and counts.loc[2, 1] == 1 and counts.loc[2, 2] == 2
    assert shares.loc[2].sum() == pytest.approx(1.0)
    lag = pd.DataFrame(0.0, index=names, columns=names)
    lag.loc["A", "B"] = 2.5
    pairs = al.cross_group_pairs(d, meta, lag)
    assert set(pairs["series"]) == {"A", "B"} and pairs["mutual"].all()
    assert pairs.set_index("series").at["A", "dtw_avg_lag"] == 2.5
    roles = pd.DataFrame({"mnemonic": ["A", "Z"], "role": ["leading", "coincident"]})
    o = al.indicator_overlap(pairs, roles, names).set_index("role")
    assert o.at["leading", "n_cross_group_pairs"] == 1  # mutual pair counted once
    assert o.at["leading", "n_pairs_with_indicator"] == 1
    assert o.at["leading", "expected_share_random_pairs"] == pytest.approx(1 - (3 / 4) * (2 / 3))
    assert o.at["leading or coincident", "n_indicators_kept"] == 1  # Z is not in the series
    assert list(al.trend_labels(meta, names)) == [
        "first difference",
        "first difference",
        "first difference",
        "levels",
    ]


@pytest.fixture(scope="module")
def small_input(synth_levels) -> SelectionInput:
    cols = [
        "INDPRO",
        "IPFINAL",
        "PAYEMS",
        "UNRATE",
        "HOUST",
        "M2SL",
        "GS10",
        "T10YFFM",
        "CPIAUCSL",
        "S&P 500",
    ]
    lv = synth_levels.loc["1960-01":"1979-12", cols]
    tr = lv.diff().iloc[1:].reindex(lv.index).bfill()
    meta = load_metadata(REPO / "data" / "metadata" / "fredmd_series.csv").loc[cols]
    return SelectionInput(
        target="INDPRO",
        candidates=cols[1:],
        levels=lv,
        transformed=tr,
        metadata=meta,
        train_start=lv.index[0],
        train_end=lv.index[-1],
        seed=0,
    )


def test_dtw_matrix_is_symmetric_and_uses_the_selector(small_input):
    from fredpipe.selection.dtw.selector import DTWSelector

    params = {"fw_mode": "diff", "window": 12}
    m = al.dtw_matrix(small_input, params)
    d = m.distance.to_numpy()
    assert (
        np.allclose(d, d.T) and np.all(np.diag(d) == 0) and np.all(d[~np.eye(10, dtype=bool)] > 0)
    )
    assert m.max_asymmetry <= 1e-9 * np.abs(d).max()
    # row INDPRO is exactly the dtw selector's ranking scores
    res = DTWSelector(**params).select(small_input)
    pd.testing.assert_series_equal(
        m.raw.loc["INDPRO", res.scores.index], res.scores, check_names=False
    )
    # lags flip sign with the direction
    lag = m.lag.to_numpy()
    off = ~np.eye(10, dtype=bool)
    assert np.allclose(lag[off], -lag.T[off])


def test_asymmetric_matrix_is_rejected(small_input, monkeypatch):
    from fredpipe.selection.dtw.selector import DTWSelector

    real = DTWSelector.select

    def skewed(self, inp):
        res = real(self, inp)
        for c in res.diagnostics["per_candidate"]:
            if inp.target == "INDPRO":
                res.diagnostics["per_candidate"][c]["distance"] *= 1.01
        return res

    monkeypatch.setattr(DTWSelector, "select", skewed)
    with pytest.raises(AssertionError, match="not symmetric"):
        al.dtw_matrix(small_input, {"fw_mode": "diff"})


def test_correlation_matrix_is_one_minus_abs_pearson(small_input):
    m = al.correlation_matrix(small_input)
    expected = 1 - small_input.transformed.corr().abs()
    np.testing.assert_allclose(m.distance.to_numpy(), expected.to_numpy(), atol=1e-12)


def test_run_q1_end_to_end_on_synthetic_vintage(tmp_path, synth_vintage, monkeypatch):
    from fredpipe.analysis.q1 import SUMMARY_NAME, run_q1

    cfg = yaml.safe_load((REPO / "configs/experiments/main_v1_q2_indpro.yaml").read_text())
    cfg["data"].update(vintage=str(synth_vintage), train_end="1979-12", val_end="1989-12")
    cfg["data"]["metadata"] = str(REPO / "data/metadata/fredmd_series.csv")
    exp = tmp_path / "q1.yaml"
    exp.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "q1"
    m = run_q1(exp, out, n_perm=99, ks=[2, 3], seed=0)
    for f in (
        "dtw_matrix.csv",
        "dtw_lag_matrix.csv",
        "corr_matrix.csv",
        "alignment_stats.csv",
        "nn_group_counts.csv",
        "nn_group_shares_corr.csv",
        "cross_group_pairs.csv",
        "cross_group_pairs_corr.csv",
        "indicator_overlap.csv",
        "dtw_matrix_heatmap.png",
        "enrichment_by_group.png",
        "q1_manifest.json",
        SUMMARY_NAME,
    ):
        assert (out / f).exists(), f
    assert SUMMARY_NAME == "dtw_q1_summary.md"
    d = pd.read_csv(out / "dtw_matrix.csv", index_col=0)
    assert list(d.index) == list(d.columns) and len(d) == m["n_series"] == 30
    assert np.allclose(d.to_numpy(), d.to_numpy().T)
    assert json.loads((out / "q1_manifest.json").read_text())["train"] == ["1960-01", "1979-12"]
    stats = pd.read_csv(out / "alignment_stats.csv")
    assert set(stats["measure"]) == {"dtw", "correlation"}
    assert set(stats["labels"]) == {"group", "trend_type"}
    text = (out / SUMMARY_NAME).read_text()
    assert "Q1 group alignment" in text and "E7 ii" in text
