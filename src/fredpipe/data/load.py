"""Read a FRED-MD vintage CSV and the series metadata (F1, F2; SPEC.md §2.1–2.2)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fredpipe.utils.hashing import sha256_file

METADATA_COLUMNS = ["mnemonic", "description", "group_id", "group_name", "tcode"]
GROUP_NAMES = {
    0: "Unknown",
    1: "Output and income",
    2: "Labor market",
    3: "Housing",
    4: "Consumption, orders and inventories",
    5: "Money and credit",
    6: "Interest and exchange rates",
    7: "Prices",
    8: "Stock market",
}


@dataclass(frozen=True, eq=False)
class Vintage:
    """A loaded vintage: raw levels (PeriodIndex, freq M), the CSV's tcodes and its checksum."""

    path: Path
    sha256: str
    levels: pd.DataFrame
    tcodes: pd.Series  # index = mnemonic, int


def load_vintage(path: str | Path) -> Vintage:
    """Read a McCracken–Ng FRED-MD CSV.

    Row 0 is the header (``sasdate`` + mnemonics), row 1 the tcodes (first cell ``Transform:``),
    data from row 2 with ``M/D/YYYY`` dates. Trailing empty rows are dropped. The returned
    frame has a monthly ``PeriodIndex`` and float columns.
    """
    path = Path(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.columns[0].strip().lower() != "sasdate":
        raise ValueError(f"{path}: first header cell must be 'sasdate', got {raw.columns[0]!r}")
    if not str(raw.iloc[0, 0]).strip().lower().startswith("transform"):
        raise ValueError(f"{path}: row 1 must hold the tcodes (first cell 'Transform:')")
    cols = [c.strip() for c in raw.columns[1:]]
    if len(set(cols)) != len(cols):
        raise ValueError(f"{path}: duplicate mnemonics in header")
    tcodes = pd.Series(
        [int(float(x)) for x in raw.iloc[0, 1:]], index=cols, dtype=int, name="tcode"
    )
    body = raw.iloc[1:].copy()
    body = body[body.iloc[:, 0].str.strip() != ""]
    dates = pd.to_datetime(body.iloc[:, 0].str.strip(), format="%m/%d/%Y")
    values = body.iloc[:, 1:].replace("", float("nan")).astype(float)
    values.columns = cols
    values.index = pd.PeriodIndex(dates, freq="M", name="date")
    if not values.index.is_monotonic_increasing or values.index.has_duplicates:
        raise ValueError(f"{path}: dates must be unique and increasing")
    expected = pd.period_range(values.index[0], values.index[-1], freq="M")
    if len(expected) != len(values.index):
        raise ValueError(f"{path}: monthly dates have gaps")
    bad = sorted(set(tcodes) - set(range(1, 8)))
    if bad:
        raise ValueError(f"{path}: unknown tcodes {bad}")
    return Vintage(path=path, sha256=sha256_file(path), levels=values, tcodes=tcodes)


def load_metadata(path: str | Path) -> pd.DataFrame:
    """Read ``fredmd_series.csv``; index = mnemonic."""
    m = pd.read_csv(path, dtype={"mnemonic": str, "description": str, "group_name": str})
    missing = set(METADATA_COLUMNS) - set(m.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    m["group_id"] = m["group_id"].astype(int)
    m["tcode"] = m["tcode"].astype(int)
    return m.set_index("mnemonic")[METADATA_COLUMNS[1:]]


def reconcile_metadata(vintage: Vintage, metadata: pd.DataFrame) -> pd.DataFrame:
    """Metadata for exactly the vintage's series, with the vintage's own tcodes.

    - tcodes that disagree with the table: warn; **the CSV's tcode wins** (SPEC.md §2.1).
    - series missing from the table: ``group_id = 0`` ("Unknown") and a warning (SPEC.md §2.2).
    """
    rows = []
    unknown = []
    for m, tc in vintage.tcodes.items():
        if m in metadata.index:
            r = metadata.loc[m]
            if int(r["tcode"]) != int(tc):
                warnings.warn(
                    f"tcode for {m}: vintage says {tc}, metadata says {int(r['tcode'])}; using {tc}",
                    stacklevel=2,
                )
            rows.append((m, r["description"], int(r["group_id"]), r["group_name"], int(tc)))
        else:
            unknown.append(m)
            rows.append((m, m, 0, GROUP_NAMES[0], int(tc)))
    if unknown:
        warnings.warn(
            f"{len(unknown)} vintage series not in metadata (group_id=0): {unknown[:10]}",
            stacklevel=2,
        )
    return pd.DataFrame(rows, columns=METADATA_COLUMNS).set_index("mnemonic")


def load_recessions(path: str | Path) -> pd.DataFrame:
    """Read NBER peaks and troughs as monthly Periods (columns ``peak``, ``trough``)."""
    r = pd.read_csv(path, dtype=str)
    return pd.DataFrame(
        {
            "peak": [pd.Period(p, freq="M") for p in r["peak"]],
            "trough": [pd.Period(t, freq="M") for t in r["trough"]],
        }
    )


def recession_indicator(index: pd.PeriodIndex, recessions: pd.DataFrame) -> pd.Series:
    """True for months in a recession: after the peak, up to and including the trough.

    This matches FRED's USREC convention (the peak month itself counts as expansion).
    """
    flag = pd.Series(False, index=index, name="is_recession")
    for peak, trough in zip(recessions["peak"], recessions["trough"], strict=True):
        flag[(index > peak) & (index <= trough)] = True
    return flag
