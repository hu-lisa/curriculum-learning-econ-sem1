"""Select existing auxiliary series for fredpipe's shared forecasting model."""

from __future__ import annotations

from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from fredpipe.selection.base import BaseSelector, SelectionInput, SelectionResult
from fredpipe.selection.registry import register_selector

from .scores import score_candidates


def _training_data(inp):
    panel = inp.transformed
    if not panel.index.equals(pd.period_range(inp.train_start, inp.train_end, freq="M")):
        raise ValueError("Expected consecutive training months only")
    y = panel[inp.target]
    if not np.isfinite(y).all() or y.nunique() < 2:
        raise ValueError("Target must be finite and nonconstant")
    x = panel[inp.candidates]
    excluded = {}
    for c in x:
        if not np.isfinite(x[c]).all():
            excluded[c] = "nonfinite"
        elif x[c].nunique() < 2:
            excluded[c] = "constant"
    return x.drop(columns=list(excluded)), y, excluded


def _filter(order, frame, cap, size=None):
    """Greedy absolute-correlation filter. Rejections never relax the requested cap."""
    if cap is not None and (
        isinstance(cap, bool) or not isinstance(cap, Real) or not 0 <= cap <= 1
    ):
        raise ValueError("correlation_cap must be null or a number between 0 and 1")
    corr = frame.corr().abs()
    selected = []
    conflicts = {}
    for name in order:
        if selected and cap is not None:
            earlier = corr.loc[name, selected]
            if earlier.max() > cap + 1e-12:
                conflicts[name] = earlier.idxmax()
                continue
        selected.append(name)
        if len(selected) == size:
            break
    pairs = corr.loc[selected, selected].to_numpy()[np.triu_indices(len(selected), 1)]
    return selected, dict(
        blocked_by=conflicts,
        max_abs_corr=float(pairs.max()) if pairs.size else None,
        mean_abs_corr=float(pairs.mean()) if pairs.size else None,
    )


def _priority(scores, common_k, idiosyncratic_k, both_k):
    """Reserve positive LASSO picks, reassign any unfilled slots to the common ranking."""
    ranks = scores[["common", "residual"]].sort_index().copy()
    ranks["joint"] = ranks.rank(pct=True).min(axis=1)
    positive = ranks[ranks.residual > 0]
    both = positive[positive.common > 0].nlargest(both_k, "joint").index
    picks = dict.fromkeys(both, "both")
    common = ranks.sort_values("common", ascending=False, kind="stable").index
    residual = positive.sort_values("residual", ascending=False, kind="stable").index
    available = set(residual).difference(picks)
    n_resid = min(idiosyncratic_k, len(available))
    n_common = common_k + idiosyncratic_k + both_k - n_resid - len(picks)
    while n_common or n_resid:
        if n_common:
            reserve = len(available) == n_resid
            name = next(c for c in common if c not in picks and not (reserve and c in available))
            picks[name] = "common"
            available.discard(name)
            n_common -= 1
        if n_resid:
            name = next(c for c in residual if c in available)
            picks[name] = "residual"
            available.remove(name)
            n_resid -= 1
    anchors = [c for c in residual if picks.get(c) in ("both", "residual")]
    return picks, list(dict.fromkeys([*anchors, *common]))


@register_selector("pca_lasso")
class PCALassoSelector(BaseSelector):
    """PCA common-component ranking plus residual LASSO, with an optional diversity cap."""

    output_kind = "subset"
    scaled = False
    default_params = dict(
        n_factors=1,
        scoring_horizons=[1],
        cv_splits=3,
        common_k=5,
        idiosyncratic_k=5,
        both_k=5,
        correlation_cap=None,
    )

    def select(self, inp: SelectionInput) -> SelectionResult:
        frame, y, excluded = _training_data(inp)
        # Match the original study's FRED column order for cyclic LASSO updates.
        frame = frame[inp.transformed.columns.intersection(frame.columns, sort=False)]
        p = self.params
        quotas = [p[k] for k in ("common_k", "idiosyncratic_k", "both_k")]
        if any(type(v) is not int or v < 0 for v in quotas) or not sum(quotas):
            raise ValueError("Selection quotas must be nonnegative integers with a positive sum")
        size = sum(quotas)
        if size > len(frame.columns):
            raise ValueError(
                f"Requested {size} auxiliaries but only {len(frame.columns)} are eligible"
            )
        k = p["n_factors"]
        if type(k) is not int or not 1 <= k < len(frame.columns):
            raise ValueError("n_factors must be a positive integer below the candidate count")
        if type(p["cv_splits"]) is not int or p["cv_splits"] < 2:
            raise ValueError("cv_splits must be an integer >= 2")
        hs = p["scoring_horizons"]
        if (
            not isinstance(hs, list)
            or not hs
            or any(type(h) is not int or h < 1 for h in hs)
            or len(set(hs)) != len(hs)
        ):
            raise ValueError("scoring_horizons must be a list of distinct positive months")
        scores, details = score_candidates(
            frame, y, n_factors=k, scaled=self.scaled, horizons=hs, cv_splits=p["cv_splits"]
        )
        picks, priority = _priority(scores, *quotas)
        cap = p["correlation_cap"]
        chosen, info = _filter(list(picks) if cap is None else priority, frame, cap, size)
        if len(chosen) < size:
            raise ValueError(
                f"correlation_cap={cap} admitted {len(chosen)} of {size} requested auxiliaries"
            )
        scores["group"] = [picks.get(c, "common") if c in chosen else "" for c in scores.index]
        info.update(
            excluded=excluded,
            scaled=self.scaled,
            penalties=details,
            positive_residuals=int((scores.residual > 0).sum()),
            candidates=scores.to_dict(orient="index"),
        )
        return SelectionResult(kind="subset", selected=chosen, diagnostics=info)

    def save_artifacts(self, inp: SelectionInput, result: SelectionResult, out_dir: Path) -> None:
        out_dir.mkdir(exist_ok=True, parents=True)
        pd.DataFrame.from_dict(result.diagnostics["candidates"], orient="index").to_csv(
            out_dir / "candidate_scores.csv", index_label="series"
        )


@register_selector("scaled_pca_lasso")
class ScaledPCALassoSelector(PCALassoSelector):
    """Reweight each standardized candidate by its own training-only predictive slope."""

    scaled = True


@register_selector("random_capped")
class CappedRandomSelector(BaseSelector):
    """Filter the same permutation as random_k for each draw before the shared k cutoff."""

    output_kind = "ranking"
    default_params = {"n_draws": 20, "correlation_cap": 0.40}

    def select(self, inp: SelectionInput) -> SelectionResult:
        frame, _, excluded = _training_data(inp)
        order = np.random.default_rng(inp.seed).permutation(len(inp.candidates))
        names = [inp.candidates[i] for i in order if inp.candidates[i] not in excluded]
        chosen, info = _filter(names, frame, self.params["correlation_cap"])
        info.update(excluded=excluded, selection_seed=inp.seed)
        return SelectionResult(kind="ranking", selected=chosen, diagnostics=info)

    def cache_key_params(self) -> dict:
        return {"correlation_cap": self.params["correlation_cap"]}
