"""Write a run's BasicTS dataset: ``{train,val,test}_data.npy``, timestamps and ``meta.json``
(F30–F32; SPEC.md §3.5).

- Column 0 is the target, then the selected series (rank order for ``ranking``, alphabetical
  for ``subset``) or the derived columns for ``derived``.
- Rows are months (float32). ``val`` and ``test`` files start ``input_len`` months early, so the
  first validation/test month gets a full input window and every test target month appears in
  exactly one window.
- BasicTS 1.1.0 writes ``test_results/*.npy`` as raw memory maps without a .npy header;
  :func:`read_test_results` reads them with the shapes recorded here.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.config import CutoffConfig
from fredpipe.data.panel import Panel
from fredpipe.selection.base import SelectionResult
from fredpipe.selection.cutoff import apply_cutoff

SPLITS = ("train", "val", "test")


def extra_columns(
    result: SelectionResult, cutoff: CutoffConfig, k: int | str | None
) -> list[str] | None:
    """The columns that go next to the target, by output kind. ``None`` = skip this run.

    - ranking: the shared cutoff, kept in rank order;
    - subset: the set as returned, sorted alphabetically (order means nothing);
    - derived: the new column names, in the module's order.
    """
    if result.kind == "ranking":
        return apply_cutoff(result, cutoff, k)
    if result.kind == "subset":
        return sorted(result.selected)
    if result.kind == "derived":
        return list(result.selected)
    raise ValueError(f"unknown kind {result.kind!r}")


def build_matrix(
    panel: Panel, extra: list[str], derived: pd.DataFrame | None = None, input_len: int = 0
) -> pd.DataFrame:
    """Target + extra columns over every panel month (transformed view).

    For derived outputs, ``derived`` holds the module's ``transform()`` output for all months.
    Missing derived values are only tolerated in the first ``input_len`` panel months (filled
    with 0 and a warning); anywhere else they are an error.
    """
    if derived is None:
        missing = [c for c in extra if c not in panel.transformed.columns]
        if missing:
            raise KeyError(f"selected series not in the panel: {missing}")
        return panel.transformed[[panel.target, *extra]].astype(float)
    if list(derived.columns) != list(extra):
        raise ValueError(f"transform() returned {list(derived.columns)}, expected {extra}")
    if not derived.index.equals(panel.transformed.index):
        raise ValueError("transform() must return every panel month")
    clash = set(extra) & set(panel.transformed.columns)
    if clash:
        raise ValueError(f"derived columns clash with series names: {sorted(clash)}")
    d = derived.astype(float)
    late_nan = d.iloc[input_len:].isna().any()
    if late_nan.any():
        raise ValueError(
            f"derived columns have missing values after the first {input_len} months: "
            f"{list(late_nan[late_nan].index)}"
        )
    if d.isna().any().any():
        warnings.warn(
            "derived columns: missing values in the first input_len months filled with 0",
            stacklevel=2,
        )
        d = d.fillna(0.0)
    return pd.concat([panel.transformed[[panel.target]].astype(float), d], axis=1)


def split_rows(index: pd.PeriodIndex, panel: Panel, input_len: int) -> dict[str, np.ndarray]:
    """Boolean row masks: train = [train_start, train_end]; val = [val_start − L, val_end];
    test = [test_start − L, end]."""
    (ts, te), (vs, ve), (xs, xe) = panel.train, panel.val, panel.test
    if vs - input_len < ts:
        raise ValueError(f"input_len={input_len} is longer than the training period")
    return {
        "train": np.asarray((index >= ts) & (index <= te)),
        "val": np.asarray((index >= vs - input_len) & (index <= ve)),
        "test": np.asarray((index >= xs - input_len) & (index <= xe)),
    }


def month_timestamps(index: pd.PeriodIndex) -> np.ndarray:
    """[T, 2] float32 time features: month of year as (month − 1) / 12 in [0, 1), and
    (year − 2000) / 100."""
    return np.column_stack([(index.month - 1) / 12.0, (index.year - 2000) / 100.0]).astype(
        np.float32
    )


def write_dataset(
    matrix: pd.DataFrame,
    panel: Panel,
    *,
    input_len: int,
    horizons: list[int],
    role: str,
    out_dir: Path,
    kind: str,
) -> dict:
    """Write the split files and ``meta.json``; returns the meta dict."""
    if matrix.columns[0] != panel.target:
        raise AssertionError("the target must be column 0")
    if matrix.isna().any().any():
        bad = list(matrix.columns[matrix.isna().any()])
        raise ValueError(f"dataset has missing values in {bad}; check cleaning settings")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_len = max(horizons)
    masks = split_rows(matrix.index, panel, input_len)
    meta: dict = {
        "columns": list(matrix.columns),
        "target": panel.target,
        "target_col": 0,
        "kind": kind,
        "role": role,
        "input_len": input_len,
        "horizons": list(horizons),
        "output_len": output_len,
        "dtype": "float32",
        "dates": {},
        "n_rows": {},
        "n_windows": {},
        "split": {
            s: [str(a), str(b)]
            for s, (a, b) in (("train", panel.train), ("val", panel.val), ("test", panel.test))
        },
    }
    for s in SPLITS:
        part = matrix[masks[s]]
        arr = part.to_numpy(dtype=np.float32)
        np.save(out_dir / f"{s}_data.npy", arr)
        np.save(out_dir / f"{s}_timestamps.npy", month_timestamps(part.index))
        meta["dates"][s] = [str(p) for p in part.index]
        meta["n_rows"][s] = int(len(part))
        meta["n_windows"][s] = int(len(part) - input_len - output_len + 1)
    n_test_months = int(((matrix.index >= panel.test[0]) & (matrix.index <= panel.test[1])).sum())
    if meta["n_windows"]["test"] != n_test_months - output_len + 1:
        raise AssertionError("test windows do not cover every test month exactly once")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def window_target_dates(meta: dict, split: str = "test", horizon: int = 1) -> list[str]:
    """Target month of each window for ``horizon`` (1-based): window i predicts row
    ``i + input_len + horizon − 1``."""
    dates = meta["dates"][split]
    L = meta["input_len"]
    n = meta["n_windows"][split]
    return dates[L + horizon - 1 : L + horizon - 1 + n]


def read_test_results(results_dir: Path, meta: dict) -> dict[str, np.ndarray]:
    """Read BasicTS ``test_results/{inputs,prediction,targets}.npy``.

    BasicTS 1.1.0 writes these with ``np.memmap`` (raw float32, no .npy header), so they are read
    back with the shapes from ``meta.json``. Files that do carry a .npy header are also accepted.
    """
    n = meta["n_windows"]["test"]
    c = len(meta["columns"])
    shapes = {
        "inputs": (n, meta["input_len"], c),
        "prediction": (n, meta["output_len"], c),
        "targets": (n, meta["output_len"], c),
    }
    out = {}
    for name, shape in shapes.items():
        path = results_dir / f"{name}.npy"
        with open(path, "rb") as f:
            has_header = f.read(6) == b"\x93NUMPY"
        if has_header:
            arr = np.load(path)
        else:
            expected = int(np.prod(shape)) * 4
            size = path.stat().st_size
            if size != expected:
                raise ValueError(f"{path}: {size} bytes, expected {expected} for float32 {shape}")
            arr = np.array(np.memmap(path, dtype=np.float32, mode="r", shape=shape))
        if arr.shape != shape:
            raise ValueError(f"{path}: shape {arr.shape}, expected {shape}")
        out[name] = arr
    return out
