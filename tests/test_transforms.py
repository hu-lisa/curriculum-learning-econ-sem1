"""tcode transforms, log-levels view, vintage loading and the Panel (F1, F2, F7, F11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fredpipe.config import CandidatesConfig, CleaningConfig, DataConfig
from fredpipe.data.load import load_metadata, load_vintage, recession_indicator, reconcile_metadata
from fredpipe.data.panel import build_panel, candidate_pool
from fredpipe.data.transform import apply_tcode, log_levels_view

IDX = pd.period_range("2000-01", periods=6, freq="M")
X = pd.Series([1.0, 2.0, 4.0, 7.0, 11.0, 16.0], index=IDX)


@pytest.mark.parametrize(
    "tcode, expected",
    [
        (1, [1, 2, 4, 7, 11, 16]),
        (2, [np.nan, 1, 2, 3, 4, 5]),
        (3, [np.nan, np.nan, 1, 1, 1, 1]),
        (4, list(np.log([1, 2, 4, 7, 11, 16]))),
        (5, [np.nan, *np.diff(np.log([1, 2, 4, 7, 11, 16]))]),
        (6, [np.nan, np.nan, *np.diff(np.log([1, 2, 4, 7, 11, 16]), 2)]),
        # 7: Δ(x_t/x_{t-1} − 1): growth = [nan, 1, 1, .75, 4/7, 5/11]
        (7, [np.nan, np.nan, 0.0, -0.25, 4 / 7 - 0.75, 5 / 11 - 4 / 7]),
    ],
)
def test_tcodes(tcode, expected):
    np.testing.assert_allclose(
        apply_tcode(X, tcode).to_numpy(), np.array(expected, dtype=float), equal_nan=True
    )


def test_log_of_nonpositive_is_missing():
    s = pd.Series([1.0, -1.0, 2.0], index=IDX[:3])
    out = apply_tcode(s, 5)
    assert np.isnan(out.iloc[1]) and np.isnan(out.iloc[2])


def test_log_levels_rule():
    df = pd.DataFrame({"A": [1.0, 2, 3], "B": [1.0, -1, 2], "C": [1.0, 2, 3]}, index=IDX[:3])
    tc = pd.Series({"A": 5, "B": 5, "C": 2})
    out = log_levels_view(df, tc)
    np.testing.assert_allclose(out["A"], np.log([1, 2, 3]))  # tcode 5 and positive → log
    np.testing.assert_allclose(out["B"], df["B"])  # has a negative value → raw
    np.testing.assert_allclose(out["C"], df["C"])  # tcode 2 → raw


def test_load_vintage_layout(synth_vintage, synth_levels):
    v = load_vintage(synth_vintage)
    assert isinstance(v.levels.index, pd.PeriodIndex) and v.levels.index.freqstr == "M"
    assert v.levels.index[0] == pd.Period("1959-01", "M")
    assert list(v.levels.columns) == list(synth_levels.columns)
    assert v.tcodes["INDPRO"] == 5 and v.tcodes["UNRATE"] == 2
    assert len(v.sha256) == 64
    np.testing.assert_allclose(v.levels.to_numpy(), synth_levels.to_numpy(), equal_nan=True)


def test_metadata_tcode_conflict_and_unknown_series(synth_vintage, tmp_path):
    meta = load_metadata("data/metadata/fredmd_series.csv")
    v = load_vintage(synth_vintage)
    meta2 = meta.copy()
    meta2.loc["INDPRO", "tcode"] = 2
    meta2 = meta2.drop(index="VIXCLSx")
    with pytest.warns(UserWarning) as rec:
        r = reconcile_metadata(v, meta2)
    msgs = " ".join(str(w.message) for w in rec)
    assert "tcode for INDPRO" in msgs and "group_id=0" in msgs
    assert r.loc["INDPRO", "tcode"] == 5  # the CSV's own tcode wins
    assert r.loc["VIXCLSx", "group_id"] == 0


def test_shipped_metadata_is_complete():
    meta = load_metadata("data/metadata/fredmd_series.csv")
    assert set(meta["group_id"]) == set(range(1, 9))
    assert meta.index.is_unique and len(meta) >= 120


def test_recession_indicator():
    rec = pd.DataFrame({"peak": [pd.Period("2020-02", "M")], "trough": [pd.Period("2020-04", "M")]})
    idx = pd.period_range("2020-01", "2020-06", freq="M")
    assert recession_indicator(idx, rec).tolist() == [False, False, True, True, False, False]


def _data_cfg(vintage, **kw) -> DataConfig:
    P = lambda s: pd.Period(s, "M")  # noqa: E731
    base = dict(
        vintage=str(vintage),
        metadata="data/metadata/fredmd_series.csv",
        recessions="data/metadata/nber_recessions.csv",
        targets=["INDPRO"],
        candidates=CandidatesConfig(),
        start=P("1960-01"),
        end=P("2024-12"),
        train_end=P("2004-12"),
        val_end=P("2014-12"),
    )
    base.update(kw)
    return DataConfig(**base)


def test_panel_alignment_and_target_first(synth_vintage):
    v = load_vintage(synth_vintage)
    meta = load_metadata("data/metadata/fredmd_series.csv")
    panel, manifest = build_panel(v, meta, _data_cfg(synth_vintage), CleaningConfig(), "INDPRO")
    assert panel.transformed.columns[0] == "INDPRO" and panel.levels.columns[0] == "INDPRO"
    assert panel.transformed.index[0] == pd.Period("1960-01", "M")
    assert not panel.transformed.isna().any().any()
    assert panel.train == (pd.Period("1960-01", "M"), pd.Period("2004-12", "M"))
    assert panel.test == (pd.Period("2015-01", "M"), pd.Period("2024-12", "M"))
    assert manifest["vintage_sha256"] == v.sha256
    tp = panel.train_only()
    assert (
        tp.transformed.index[-1] == pd.Period("2004-12", "M") and tp.levels.index[-1] == tp.train[1]
    )
    # start must leave room for second differences
    with pytest.raises(ValueError, match="too early"):
        build_panel(
            v,
            meta,
            _data_cfg(synth_vintage, start=pd.Period("1959-02", "M")),
            CleaningConfig(),
            "INDPRO",
        )


def test_candidate_rules(synth_vintage):
    v = load_vintage(synth_vintage)
    meta = reconcile_metadata(v, load_metadata("data/metadata/fredmd_series.csv"))
    cols = list(v.levels.columns)
    allc = candidate_pool("INDPRO", cols, meta, CandidatesConfig("all"))
    assert "INDPRO" not in allc and len(allc) == len(cols) - 1
    ex = candidate_pool("INDPRO", cols, meta, CandidatesConfig("exclude_target_group"))
    assert all(meta.loc[c, "group_id"] != 1 for c in ex)
    only = candidate_pool("INDPRO", cols, meta, CandidatesConfig("only_groups", groups=[7]))
    assert set(only) == {"CPIAUCSL", "PCEPI", "OILPRICEx"}
    lst = candidate_pool("INDPRO", cols, meta, CandidatesConfig("list", series=["UNRATE", "GS10"]))
    assert lst == ["UNRATE", "GS10"]
