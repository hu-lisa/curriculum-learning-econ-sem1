"""The Panel: both data views + metadata + split dates, one per experiment × target (SPEC.md §3.1)."""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fredpipe.config import CandidatesConfig, CleaningConfig, DataConfig
from fredpipe.data.clean import clean, describe
from fredpipe.data.load import Vintage, reconcile_metadata
from fredpipe.data.split import SplitDates
from fredpipe.data.transform import MAX_TCODE_LAG, transform_frame
from fredpipe.utils.hashing import to_jsonable


@dataclass(frozen=True, eq=False)
class Panel:
    """Prepared data for one target.

    ``levels`` holds raw (unlogged) levels; build the log-levels view with
    :func:`fredpipe.data.transform.log_levels_view`. Both views are forward-filled from earlier
    months only (across split boundaries, never backwards). ``levels`` may keep leading gaps for
    late-starting series; ``transformed`` fills them with the training median, so it has no
    missing values.
    Column 0 of both frames is the target.

    ``target_raw`` is the target with its tcode applied and NOTHING else (no outlier removal, no
    filling): the published data, used as the truth when scoring forecasts. It is never given to
    a selector or a model.
    """

    target: str
    levels: pd.DataFrame  # PeriodIndex (freq="M"), columns = series; log applied per view rule
    transformed: pd.DataFrame  # tcodes applied, outliers/missing handled, aligned
    metadata: pd.DataFrame  # index = mnemonic
    train: tuple[pd.Period, pd.Period]
    val: tuple[pd.Period, pd.Period]
    test: tuple[pd.Period, pd.Period]
    dropped: pd.DataFrame  # mnemonic, reason
    target_raw: pd.Series | None = None  # tcode applied, not cleaned; the scoring truth

    @property
    def split(self) -> SplitDates:
        return SplitDates(train=self.train, val=self.val, test=self.test)

    @property
    def candidates(self) -> list[str]:
        return [c for c in self.transformed.columns if c != self.target]

    def train_only(self) -> Panel:
        """The same panel truncated at the end of training (used to build SelectionInput)."""
        end = self.train[1]
        return dataclasses.replace(
            self,
            levels=self.levels.loc[:end].copy(),
            transformed=self.transformed.loc[:end].copy(),
            target_raw=None if self.target_raw is None else self.target_raw.loc[:end].copy(),
        )


def candidate_pool(
    target: str, vintage_cols: list[str], metadata: pd.DataFrame, rule: CandidatesConfig
) -> list[str]:
    """Apply the candidate pool rule (F4). Returns candidates in vintage column order."""
    others = [c for c in vintage_cols if c != target]
    if rule.rule == "all":
        return others
    if rule.rule == "exclude_target_group":
        g = int(metadata.loc[target, "group_id"])
        if g == 0:
            warnings.warn(
                f"target {target} has unknown group; exclude_target_group excludes nothing",
                stacklevel=2,
            )
            return others
        return [c for c in others if int(metadata.loc[c, "group_id"]) != g]
    if rule.rule == "only_groups":
        gs = set(rule.groups or [])
        return [c for c in others if int(metadata.loc[c, "group_id"]) in gs]
    if rule.rule == "list":
        missing = sorted(set(rule.series or []) - set(vintage_cols))
        if missing:
            raise ValueError(f"candidates.series not in vintage: {missing}")
        keep = set(rule.series or [])
        return [c for c in others if c in keep]
    raise ValueError(f"unknown candidate rule {rule.rule!r}")


def build_panel(
    vintage: Vintage,
    metadata: pd.DataFrame,
    data_cfg: DataConfig,
    cleaning_cfg: CleaningConfig,
    target: str,
) -> tuple[Panel, dict]:
    """Prepare one target's panel (README §5 step 2) and a JSON-ready manifest.

    Transforms run on the full vintage history (they only use past values), then the panel is
    cut to ``[start, end]`` and cleaned with training-month statistics.
    """
    if target not in vintage.levels.columns:
        raise ValueError(f"target {target!r} is not in vintage {vintage.path.name}")
    meta = reconcile_metadata(vintage, metadata)
    cols = [
        target,
        *candidate_pool(target, list(vintage.levels.columns), meta, data_cfg.candidates),
    ]

    first, last = vintage.levels.index[0], vintage.levels.index[-1]
    if data_cfg.start < first + MAX_TCODE_LAG:
        raise ValueError(
            f"data.start {data_cfg.start} too early: the vintage starts {first} and tcodes need "
            f"{MAX_TCODE_LAG} months, so start must be >= {first + MAX_TCODE_LAG}"
        )
    if data_cfg.end > last:
        raise ValueError(f"data.end {data_cfg.end} is after the vintage's last month {last}")

    raw = vintage.levels[cols]
    transformed = transform_frame(raw, vintage.tcodes[cols]).loc[data_cfg.start : data_cfg.end]
    levels = raw.loc[data_cfg.start : data_cfg.end]
    split = SplitDates.from_ends(data_cfg.start, data_cfg.train_end, data_cfg.val_end, data_cfg.end)

    res = clean(transformed, levels, split, cleaning_cfg, target)
    kept = list(res.transformed.columns)
    panel = Panel(
        target=target,
        levels=res.levels[kept],
        transformed=res.transformed[kept],
        metadata=meta.loc[kept],
        train=res.split.train,
        val=res.split.val,
        test=res.split.test,
        dropped=res.dropped,
        target_raw=transformed[target].reindex(res.transformed.index).rename(target),
    )
    manifest = {
        "target": target,
        "vintage_path": str(vintage.path),
        "vintage_sha256": vintage.sha256,
        "split": res.split.to_dict(),
        "candidate_rule": dataclasses.asdict(data_cfg.candidates),
        "n_candidates_in_pool": len(cols) - 1,
        "n_series_kept": len(kept),
        "n_candidates_kept": len(kept) - 1,
        "cleaning": {**dataclasses.asdict(cleaning_cfg), **describe(res)},
    }
    return panel, manifest


def _with_date_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "date", [str(p) for p in df.index])
    return out.reset_index(drop=True)


def save_prepared(panel: Panel, manifest: dict, out_dir: Path) -> None:
    """Write prepared/<target>/ outputs (SPEC.md §5). Dates are stored as ``YYYY-MM`` strings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _with_date_column(panel.levels).to_parquet(out_dir / "panel_levels.parquet", index=False)
    _with_date_column(panel.transformed).to_parquet(
        out_dir / "panel_transformed.parquet", index=False
    )
    panel.dropped.to_csv(out_dir / "dropped_series.csv", index=False)
    (out_dir / "data_manifest.json").write_text(json.dumps(to_jsonable(manifest), indent=2))


def read_prepared_frame(path: Path) -> pd.DataFrame:
    """Read a panel parquet written by :func:`save_prepared` back with a PeriodIndex."""
    df = pd.read_parquet(path)
    df.index = pd.PeriodIndex(df.pop("date"), freq="M", name="date")
    return df
