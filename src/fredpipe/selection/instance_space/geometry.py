"""Shared series-by-feature map, deterministic ranks, and projection audit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .features import EPS, feature_table, finite_block


@dataclass
class InstanceMap:
    features: pd.DataFrame
    flags: dict
    scaling: pd.DataFrame
    standardized: pd.DataFrame
    loadings: pd.DataFrame
    variance: pd.DataFrame
    coordinates: pd.DataFrame
    distances: pd.DataFrame
    full_distances: pd.DataFrame
    block: tuple[str, str, int]


def distance_table(points: pd.DataFrame) -> pd.DataFrame:
    values = cdist(points.to_numpy(), points.to_numpy(), metric="euclidean")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite map distance")
    return pd.DataFrame(values, index=points.index, columns=points.index)


def fit_geometry(features: pd.DataFrame):
    from sklearn.decomposition import PCA

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("nonfinite feature table")
    features = features.sort_index()
    means, sd = features.mean(), features.std(ddof=0)
    keep = sd > EPS
    scaling = pd.DataFrame({"mean": means, "population_sd": sd, "retained": keep})
    z = (features.loc[:, keep] - means[keep]) / sd[keep]
    if z.shape[1] < 2 or np.linalg.matrix_rank(z.to_numpy()) < 2:
        raise ValueError("need at least two independent nonconstant feature dimensions")
    pca = PCA(n_components=2, svd_solver="full", whiten=False)
    axes = ["PC1", "PC2"]
    xy = pd.DataFrame(pca.fit_transform(z), index=z.index, columns=axes)
    loadings = pd.DataFrame(pca.components_.T, index=z.columns, columns=axes)
    scaling["pca_center"] = pd.Series(pca.mean_, index=z.columns)
    variance = pd.DataFrame(
        {
            "eigenvalue": pca.explained_variance_,
            "explained_variance_ratio": pca.explained_variance_ratio_,
        },
        index=axes,
    )
    return scaling, z, loadings, variance, xy


@lru_cache(maxsize=4)
def _fit(ids: tuple[str, ...], dates: tuple[int, ...], payload: bytes) -> InstanceMap:
    # Content-keyed, not seed- or object-keyed; both selectors and the artifact hook reuse
    # one fitted map per identical training block within a process. No external data/cache.
    index = (
        pd.PeriodIndex.from_ordinals(dates, freq="M")
        if hasattr(pd.PeriodIndex, "from_ordinals")
        else pd.PeriodIndex(ordinal=dates, freq="M")
    )
    block = pd.DataFrame(
        np.frombuffer(payload, dtype=np.float64).reshape(len(dates), len(ids)),
        index=index,
        columns=list(ids),
    )
    f, flags = feature_table(block)
    scaling, z, loadings, variance, xy = fit_geometry(f)
    return InstanceMap(
        f,
        flags,
        scaling,
        z,
        loadings,
        variance,
        xy,
        distance_table(xy),
        distance_table(z),
        (str(index[0]), str(index[-1]), len(index)),
    )


def training_map(inp) -> InstanceMap:
    if inp.target in inp.candidates or len(set(inp.candidates)) != len(inp.candidates):
        raise ValueError("invalid candidate universe")
    ids = tuple(sorted([inp.target, *inp.candidates]))
    frame = inp.transformed.loc[:, list(ids)]
    if not len(frame) or frame.index.min() < inp.train_start or frame.index.max() > inp.train_end:
        raise ValueError("transformed view lies outside declared training bounds or is empty")
    block = finite_block(frame)
    return _fit(
        ids,
        tuple(int(d) for d in block.index.asi8),
        np.ascontiguousarray(block.to_numpy(dtype=np.float64)).tobytes(),
    )


def nearest(dist: pd.DataFrame, target: str) -> list[str]:
    return sorted((s for s in dist.index if s != target), key=lambda s: (dist.loc[s, target], s))


def farthest_first(dist: pd.DataFrame, target: str) -> tuple[list[str], dict[str, float]]:
    remaining = sorted(s for s in dist.index if s != target)
    minimum = dist.loc[remaining, target].copy()
    order, marginal = [], {}
    while remaining:
        chosen = min(remaining, key=lambda s: (-minimum.loc[s], s))
        order.append(chosen)
        marginal[chosen] = float(minimum.loc[chosen])
        remaining.remove(chosen)
        minimum = pd.Series(
            np.minimum(minimum.loc[remaining], dist.loc[remaining, chosen]),
            index=remaining,
            dtype=float,
        )
    return order, marginal


def audit(m: InstanceMap, target: str) -> dict:
    near = nearest(m.distances, target)[:5]
    full = nearest(m.full_distances, target)[:5]
    cover = farthest_first(m.distances, target)[0][:5]
    result = {
        "near_2d_top5": near,
        "near_full_top5": full,
        "coverage_top5": cover,
        "projection_overlap": sorted(set(near) & set(full)),
        "near_coverage_overlap": sorted(set(near) & set(cover)),
        "sets": {},
    }
    for name, members in [("near", near), ("coverage", cover), ("near_full", full)]:
        chosen = [target, *members]
        summaries = {}
        for space, dist in [("pca2", m.distances), ("full", m.full_distances)]:
            d = dist.loc[chosen, chosen].to_numpy()
            pairs = d[np.triu_indices(len(chosen), 1)]
            closest = dist.loc[:, chosen].min(axis=1)
            summaries[space] = {
                "mean_pairwise_including_target": float(pairs.mean()) if len(pairs) else 0.0,
                "max_pairwise_including_target": float(pairs.max()) if len(pairs) else 0.0,
                "cover_radius": float(closest.max()),
                "mean_distance_to_selected_or_target": float(closest.mean()),
            }
        result["sets"][name] = summaries
    return result
