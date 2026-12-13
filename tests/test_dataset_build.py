"""Dataset build (SPEC.md §3.5, §6): overlap rows, window counts, column order, alignment."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from basicts.data import BasicTSForecastingDataset

from fredpipe.build.basicts_dataset import (
    build_matrix,
    extra_columns,
    month_timestamps,
    read_test_results,
    window_target_dates,
    write_dataset,
)
from fredpipe.config import CutoffConfig
from fredpipe.data.panel import Panel
from fredpipe.selection.base import SelectionResult

P = lambda s: pd.Period(s, "M")  # noqa: E731


@pytest.fixture()
def panel() -> Panel:
    idx = pd.period_range("2000-01", "2009-12", freq="M")
    df = pd.DataFrame(
        {
            "T": np.arange(len(idx), dtype=float),
            "B": 1000 + np.arange(len(idx)),
            "A": -np.arange(len(idx)),
        },
        index=idx,
    )
    meta = pd.DataFrame(
        {"group_id": [1, 2, 3], "group_name": "x", "tcode": 1}, index=["T", "B", "A"]
    )
    return Panel(
        target="T",
        levels=df,
        transformed=df,
        metadata=meta,
        train=(P("2000-01"), P("2005-12")),
        val=(P("2006-01"), P("2007-12")),
        test=(P("2008-01"), P("2009-12")),
        dropped=pd.DataFrame(columns=["mnemonic", "reason"]),
    )


@pytest.mark.parametrize("L", [1, 6, 12])
def test_overlap_rows_and_window_counts(panel, tmp_path, L):
    m = build_matrix(panel, ["B", "A"])
    meta = write_dataset(
        m, panel, input_len=L, horizons=[1], role="pooled", out_dir=tmp_path, kind="ranking"
    )
    tr, va, te = (np.load(tmp_path / f"{s}_data.npy") for s in ("train", "val", "test"))
    assert tr.dtype == np.float32
    assert meta["dates"]["train"][0] == "2000-01" and meta["dates"]["train"][-1] == "2005-12"
    assert (
        meta["dates"]["val"][0] == str(P("2006-01") - L) and meta["dates"]["val"][-1] == "2007-12"
    )
    assert (
        meta["dates"]["test"][0] == str(P("2008-01") - L) and meta["dates"]["test"][-1] == "2009-12"
    )
    # overlap rows carry the real earlier months' values
    np.testing.assert_array_equal(
        te[:L], m.loc[P("2008-01") - L : P("2007-12")].to_numpy(np.float32)
    )
    np.testing.assert_array_equal(
        va[:L], m.loc[P("2006-01") - L : P("2005-12")].to_numpy(np.float32)
    )
    # one window per test month, each test month exactly once
    assert meta["n_windows"]["test"] == 24
    assert window_target_dates(meta) == [
        str(p) for p in pd.period_range("2008-01", "2009-12", freq="M")
    ]
    ts = np.load(tmp_path / "test_timestamps.npy")
    assert ts.shape == (len(te), 2)


def test_basicts_dataset_windows_align_with_meta(panel, tmp_path):
    """The real BasicTS dataset class yields exactly one window per test month, in date order."""
    m = build_matrix(panel, ["B", "A"])
    meta = write_dataset(
        m, panel, input_len=12, horizons=[1], role="pooled", out_dir=tmp_path, kind="ranking"
    )
    ds = BasicTSForecastingDataset(
        "x", 12, 1, "test", use_timestamps=True, data_file_path=str(tmp_path)
    )
    assert len(ds) == meta["n_windows"]["test"] == 24
    dates = window_target_dates(meta)
    for i in (0, 5, 23):
        target_value = ds[i]["targets"][0, 0]
        assert target_value == m.loc[P(dates[i]), "T"]
        assert ds[i]["inputs"][-1, 0] == m.loc[P(dates[i]) - 1, "T"]


def test_column_order_by_kind(panel):
    rank = SelectionResult(kind="ranking", selected=["B", "A"])
    sub = SelectionResult(kind="subset", selected=["B", "A"])
    der = SelectionResult(kind="derived", selected=["F2", "F1"])
    top = CutoffConfig(type="top_k")
    assert extra_columns(rank, top, 2) == ["B", "A"]  # rank order
    assert extra_columns(rank, top, 1) == ["B"]
    assert extra_columns(sub, top, 1) == ["A", "B"]  # alphabetical, cutoff ignored
    assert extra_columns(der, top, 0) == ["F2", "F1"]
    m = build_matrix(panel, extra_columns(rank, top, 2))
    assert list(m.columns) == ["T", "B", "A"]


def test_derived_columns_are_appended(panel):
    d = pd.DataFrame({"F1": np.ones(len(panel.transformed))}, index=panel.transformed.index)
    m = build_matrix(panel, ["F1"], d, input_len=12)
    assert list(m.columns) == ["T", "F1"]
    d2 = d.copy()
    d2.iloc[3] = np.nan  # within the first input_len months: filled with a warning
    with pytest.warns(UserWarning):
        build_matrix(panel, ["F1"], d2, input_len=12)
    d2.iloc[40] = np.nan
    with pytest.raises(ValueError, match="missing values after"):
        build_matrix(panel, ["F1"], d2, input_len=12)
    with pytest.raises(ValueError, match="clash"):
        build_matrix(panel, ["A"], d.rename(columns={"F1": "A"}), input_len=12)


def test_target_column_zero_and_meta(panel, tmp_path):
    m = build_matrix(panel, ["A"])
    write_dataset(
        m, panel, input_len=3, horizons=[1], role="covariates", out_dir=tmp_path, kind="subset"
    )
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["columns"][0] == "T" and meta["target_col"] == 0 and meta["role"] == "covariates"
    with pytest.raises(AssertionError, match="column 0"):
        write_dataset(
            m[["A", "T"]],
            panel,
            input_len=3,
            horizons=[1],
            role="pooled",
            out_dir=tmp_path,
            kind="subset",
        )


def test_input_len_longer_than_train_fails(panel, tmp_path):
    with pytest.raises(ValueError, match="longer than the training"):
        write_dataset(
            build_matrix(panel, []),
            panel,
            input_len=80,
            horizons=[1],
            role="pooled",
            out_dir=tmp_path,
            kind="subset",
        )


def test_read_test_results_memmap_and_npy(tmp_path):
    meta = {"n_windows": {"test": 4}, "columns": ["T", "A"], "input_len": 3, "output_len": 1}
    for name, shape in (("inputs", (4, 3, 2)), ("prediction", (4, 1, 2)), ("targets", (4, 1, 2))):
        mm = np.memmap(tmp_path / f"{name}.npy", dtype=np.float32, mode="w+", shape=shape)
        mm[:] = np.arange(np.prod(shape)).reshape(shape)
        mm.flush()
        del mm
    out = read_test_results(tmp_path, meta)
    assert out["prediction"].shape == (4, 1, 2) and out["prediction"][3, 0, 1] == 7
    np.save(tmp_path / "prediction.npy", np.zeros((4, 1, 2), np.float32))  # proper .npy also works
    assert read_test_results(tmp_path, meta)["prediction"].sum() == 0
    with open(tmp_path / "targets.npy", "ab") as f:
        f.write(b"\0" * 4)
    with pytest.raises(ValueError, match="bytes"):
        read_test_results(tmp_path, meta)


def test_month_timestamps():
    ts = month_timestamps(pd.period_range("2000-01", "2000-12", freq="M"))
    np.testing.assert_allclose(ts[:, 0], np.arange(12) / 12)
    assert np.all(ts[:, 1] == 0)
