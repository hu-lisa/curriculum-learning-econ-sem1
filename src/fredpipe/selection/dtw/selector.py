"""DTW selector (Lisa's module; F20–F28), after Franses & Wiemann (2020).

Ranks candidates by DTW distance to the target over training months, closest first.

Per pair (target, candidate):

1. Pick the view (``levels`` / ``log_levels`` / ``transformed``) and trim to the lookback
   window (last ``lookback_years`` of training, or all of it).
2. Keep the months where both series are observed (late starters are compared on their
   common span, so the band ``|i − j| ≤ window`` is a lead/lag in months).
3. Scale (``znorm`` with each series' own training mean/sd, or ``none``).
4. Point cost: ``abs`` / ``squared`` on the scaled values, or the Franses–Wiemann 4-feature
   distance. ``fw_mode`` picks ONE feature type for every pair of a ranking, so all distances
   are on the same scale:

   - ``growth`` (the paper): growth rates and relative deviations, on the **unscaled** view
     (they are scale-free; a warning is logged when ``scaling: znorm`` is set). A candidate
     with a value ≤ 0 follows ``nonpositive: skip`` (ranked last, reason in diagnostics); a
     target with a value ≤ 0 is an error that points to ``fw_mode: diff``. On the log-levels
     view these are growth rates of logs, not the paper's method: a warning is logged.
   - ``diff``: differences and plain deviations on z-normalised values, for every pair.
5. Record which feature mode each pair used (``feature_mode_counts`` in diagnostics).
6. DP with Sakoe–Chiba band and normalisation; record the distance and the average signed lag
   along the optimal path (positive = candidate leads).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fredpipe.data.transform import get_view
from fredpipe.selection.base import (
    BaseSelector,
    SelectionInput,
    SelectionResult,
    ranking_from_scores,
)
from fredpipe.selection.dtw.core import average_signed_lag, dtw_from_cost, pointwise_cost
from fredpipe.selection.dtw.features import (
    MIN_POINTS,
    fw_cost_matrix,
    fw_features,
    has_nonpositive,
    znorm,
)
from fredpipe.selection.registry import register_selector

log = logging.getLogger("fredpipe.dtw")

VIEWS = ("levels", "log_levels", "transformed")
DISTANCES = ("abs", "squared", "franses_wiemann")
FW_MODES = ("growth", "diff")


@register_selector("dtw")
class DTWSelector(BaseSelector):
    """Rank candidates by DTW distance to the target (lower = more similar)."""

    output_kind = "ranking"
    views = ("levels", "transformed")
    default_params: dict[str, Any] = {
        "view": "levels",
        "scaling": "znorm",
        "distance": "franses_wiemann",
        "fw_weights": {"local": 1.0, "global": 1.0},
        "fw_mode": "growth",
        "nonpositive": "skip",
        "window": 12,
        "normalize": "n_plus_m",
        "lookback_years": None,
        "save_paths_top_n": 5,
    }

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        p = self.params
        if p["view"] not in VIEWS:
            raise ValueError(f"dtw.view must be one of {VIEWS}")
        if p["scaling"] not in ("znorm", "none"):
            raise ValueError("dtw.scaling must be znorm or none")
        if p["distance"] not in DISTANCES:
            raise ValueError(f"dtw.distance must be one of {DISTANCES}")
        if p["fw_mode"] not in FW_MODES:
            raise ValueError(f"dtw.fw_mode must be one of {FW_MODES}")
        if p["nonpositive"] == "diff_fallback":
            raise ValueError(
                "dtw.nonpositive: diff_fallback was removed because it mixed growth and difference "
                "features (different scales) in one ranking. Use fw_mode: diff to compare every "
                "pair on difference features, or nonpositive: skip with fw_mode: growth."
            )
        if p["nonpositive"] != "skip":
            raise ValueError("dtw.nonpositive must be skip (used with fw_mode: growth)")
        if p["window"] is not None and (not isinstance(p["window"], int) or p["window"] < 0):
            raise ValueError("dtw.window must be an integer >= 0 or null")
        if p["normalize"] not in ("n_plus_m", "path_length"):
            raise ValueError("dtw.normalize must be n_plus_m or path_length")
        if p["lookback_years"] is not None and (
            not isinstance(p["lookback_years"], int) or p["lookback_years"] < 1
        ):
            raise ValueError("dtw.lookback_years must be a positive integer or null")
        w = p["fw_weights"] or {}
        if set(w) - {"local", "global"}:
            raise ValueError("dtw.fw_weights keys are local and global")

    def cache_key_params(self) -> dict[str, Any]:
        # plot count does not change the ranking
        return {k: v for k, v in self.params.items() if k != "save_paths_top_n"}

    # ------------------------------------------------------------------ helpers

    def _view(self, inp: SelectionInput) -> pd.DataFrame:
        df = get_view(self.params["view"], inp.levels, inp.transformed, inp.metadata["tcode"])
        df = df.loc[: inp.train_end]
        if self.params["lookback_years"]:
            df = df.loc[inp.train_end - (12 * self.params["lookback_years"] - 1) :]
        return df

    def _scale(self, s: pd.Series) -> pd.Series:
        if self.params["scaling"] == "none":
            return s
        v = s.dropna()
        sd = v.std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            raise ValueError("constant series")
        return (s - v.mean()) / sd

    def compare(self, df: pd.DataFrame, target: str, cand: str) -> dict[str, Any]:
        """Compare one candidate with the target on view ``df`` (training months only).

        Returns a dict with ``distance`` (``inf`` if skipped), ``feature_mode`` (``None`` if
        skipped), ``flags``, ``avg_lag``, ``n_points``, the ``path`` and the two plotted series.
        """
        p = self.params
        flags: list[str] = []
        out: dict[str, Any] = {
            "distance": math.inf,
            "feature_mode": None,
            "avg_lag": None,
            "n_points": 0,
            "flags": flags,
            "path": None,
        }
        y_all, c_all = df[target], df[cand]
        try:
            y_sc_all, c_sc_all = self._scale(y_all), self._scale(c_all)
        except ValueError:
            flags.append("constant")
            return out
        common = y_all.notna() & c_all.notna()
        y, c = y_all[common].to_numpy(float), c_all[common].to_numpy(float)
        ys, cs = y_sc_all[common].to_numpy(float), c_sc_all[common].to_numpy(float)
        out["n_points"] = int(len(y))
        if len(y) < max(MIN_POINTS, 4):
            flags.append("too_short")
            return out
        if common.sum() < max(y_all.notna().sum(), c_all.notna().sum()):
            flags.append("common_span")

        if p["distance"] in ("abs", "squared"):
            cost = pointwise_cost(ys, cs, p["distance"])
            plot_y, plot_c = ys, cs
            mode = "pointwise"
        else:
            w = {"local": 1.0, "global": 1.0, **(p["fw_weights"] or {})}
            mode = p["fw_mode"]
            if mode == "diff":
                try:
                    fy, fc = fw_features(znorm(y), "diff"), fw_features(znorm(c), "diff")
                except ValueError:
                    flags.append("constant")
                    return out
            else:
                if has_nonpositive(y) or has_nonpositive(c):
                    flags.append("nonpositive_skipped")  # nonpositive: skip
                    return out
                fy, fc = fw_features(y, "growth"), fw_features(c, "growth")
            cost = fw_cost_matrix(fy, fc, float(w["local"]), float(w["global"]))
            plot_y, plot_c = ys[1:-1], cs[1:-1]  # endpoints have no complete features

        window = p["window"]
        if window is not None:
            window = max(window, abs(cost.shape[0] - cost.shape[1]))
        res = dtw_from_cost(cost, window=window, normalize=p["normalize"], return_path=True)
        out.update(
            distance=res.distance,
            feature_mode=mode,
            avg_lag=average_signed_lag(res.path),
            path=res.path,
            plot_target=plot_y,
            plot_cand=plot_c,
        )
        return out

    # ------------------------------------------------------------------ contract

    def select(self, inp: SelectionInput) -> SelectionResult:
        p = self.params
        df = self._view(inp)
        warnings_: list[str] = []
        growth = p["distance"] == "franses_wiemann" and p["fw_mode"] == "growth"
        if growth and p["scaling"] == "znorm":
            msg = (
                "scaling=znorm with fw_mode=growth: growth features use the unscaled view "
                "(they are already scale-free); znorm applies only to the warping-path plots"
            )
            log.warning(msg)
            warnings_.append(msg)
        if growth and p["view"] == "log_levels":
            msg = (
                "view=log_levels with fw_mode=growth: the features are growth rates of LOGS, "
                "not the growth rates of Franses & Wiemann (2020); use view: levels for the paper's "
                "method"
            )
            log.warning(msg)
            warnings_.append(msg)
        if growth and has_nonpositive(df[inp.target].dropna().to_numpy()):
            raise ValueError(
                f"target {inp.target} has values <= 0 in the {p['view']} view, so growth-rate "
                "features are undefined for it. Switch to fw_mode: diff (difference features on "
                "z-normalised values for every pair), or use another view."
            )
        per: dict[str, dict[str, Any]] = {}
        finite: dict[str, float] = {}
        skipped: list[str] = []
        for c in inp.candidates:
            r = self.compare(df, inp.target, c)
            per[c] = {
                "distance": r["distance"],
                "feature_mode": r["feature_mode"],
                "avg_lag": r["avg_lag"],
                "n_points": r["n_points"],
                "flags": r["flags"],
            }
            if math.isfinite(r["distance"]):
                finite[c] = r["distance"]
            else:
                skipped.append(c)
        scores = pd.Series(finite, dtype=float)
        modes = Counter(v["feature_mode"] for v in per.values() if v["feature_mode"] is not None)
        ranking = ranking_from_scores(scores, higher_is_better=False) + sorted(skipped)
        return SelectionResult(
            kind="ranking",
            selected=ranking,
            scores=scores,
            higher_is_better=False,
            diagnostics={
                "per_candidate": per,
                "skipped_ranked_last": sorted(skipped),
                "feature_mode_counts": dict(sorted(modes.items())),
                "warnings": warnings_,
                "lag_sign": "avg_lag > 0: candidate leads the target",
                "window_months": p["window"],
                "view": p["view"],
                "n_months": int(len(df)),
            },
        )

    def save_artifacts(self, inp: SelectionInput, result: SelectionResult, out_dir: Path) -> None:
        """Write ``dtw_candidates.csv`` (distance, avg lag, flags per candidate) and warping-path
        plots for the ``save_paths_top_n`` closest candidates (recomputed, not cached)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        per = result.diagnostics.get("per_candidate", {})
        rows = []
        for rank, m in enumerate(result.selected, start=1):
            d = per.get(m, {})
            dist = d.get("distance")
            rows.append(
                {
                    "rank": rank,
                    "mnemonic": m,
                    "distance": float("inf") if dist in (None, "inf") else dist,
                    "feature_mode": d.get("feature_mode"),
                    "avg_lag": d.get("avg_lag"),
                    "n_points": d.get("n_points"),
                    "flags": ";".join(d.get("flags", [])),
                    "group_id": int(inp.metadata["group_id"].get(m, 0)),
                }
            )
        pd.DataFrame(rows).to_csv(out_dir / "dtw_candidates.csv", index=False)

        n = int(self.params.get("save_paths_top_n") or 0)
        if n <= 0:
            return
        from fredpipe.report.plots import plot_warping_path

        df = self._view(inp)
        pdir = out_dir / "dtw_paths"
        pdir.mkdir(exist_ok=True)
        top = [
            m for m in result.selected if result.scores is not None and m in result.scores.index
        ][:n]
        for rank, m in enumerate(top, start=1):
            r = self.compare(df, inp.target, m)
            if r["path"] is None:
                continue
            safe = "".join(ch if ch.isalnum() else "_" for ch in m)
            plot_warping_path(
                r["plot_target"],
                r["plot_cand"],
                r["path"],
                target=inp.target,
                candidate=m,
                distance=r["distance"],
                avg_lag=r["avg_lag"],
                window=self.params["window"],
                path_out=pdir / f"{rank:02d}_{safe}.png",
            )
