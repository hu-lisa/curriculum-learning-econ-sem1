import numpy as np
import pandas as pd
import pytest

from fredpipe.selection.instance_space.features import (
    acf,
    finite_block,
    series_features,
    spectral_entropy,
    strength,
)
from fredpipe.selection.instance_space.geometry import (
    distance_table,
    farthest_first,
    fit_geometry,
    nearest,
)


def test_longest_block_earliest_and_gaps():
    dates = pd.period_range("1980-01", periods=241, freq="M")
    frame = pd.DataFrame({"A": 1.0, "B": 2.0}, index=dates).drop(dates[120])
    assert finite_block(frame).index.equals(dates[:120])
    frame.loc[dates[0], "A"] = np.nan
    assert finite_block(frame).index.equals(dates[121:])
    with pytest.raises(ValueError, match="need 120"):
        finite_block(frame.iloc[:100])


def test_features_known_signals_and_affine_invariance():
    t = np.arange(240)
    seasonal = np.sin(2 * np.pi * t / 12)
    alternating = (-1.0) ** t
    rng = np.random.default_rng(42)
    noise = rng.normal(size=len(t))
    assert acf(alternating, 1) == pytest.approx(-239 / 240)
    assert acf(alternating, 12) == pytest.approx(228 / 240)
    assert spectral_entropy(seasonal) < spectral_entropy(noise)
    a, _ = series_features(seasonal)
    b, _ = series_features(7 + 3 * seasonal)
    assert np.allclose(a, b, atol=1e-9)
    assert a[2] > 0.98
    trend, _ = series_features(t.astype(float))
    assert trend[1] > 0.98
    assert strength(np.zeros(120), np.zeros(120)) == (0.0, True)
    with pytest.raises(ValueError, match="zero or nonfinite"):
        series_features(np.ones(120))


def test_geometry_scaling_and_rank_deficiency():
    f = pd.DataFrame(
        {"a": [0.0, 1.0, 2.0, 3.0], "b": [0.0, 1.0, 0.0, 1.0], "c": 7.0}, index=list("DCBA")
    )
    scaling, z, _, variance, xy = fit_geometry(f)
    assert list(xy.index) == list("ABCD")
    assert list(z.columns) == ["a", "b"]
    assert not scaling.loc["c", "retained"]
    assert np.allclose(z.std(ddof=0), 1.0)
    assert variance.explained_variance_ratio.sum() == pytest.approx(1.0)
    assert np.allclose(distance_table(z), distance_table(xy))
    with pytest.raises(ValueError, match="independent"):
        fit_geometry(f.assign(b=f.a * 2))


def test_ties_coverage_anchor_and_nested_prefixes():
    pts = pd.DataFrame(
        {"x": [0.0, -1.0, 1.0, -3.0, 3.0], "y": 0.0}, index=["T", "B", "A", "D", "C"]
    )
    d = distance_table(pts)
    assert nearest(d, "T") == ["A", "B", "C", "D"]
    order, marginal = farthest_first(d, "T")
    assert order == ["C", "D", "A", "B"]
    assert list(marginal.values()) == [3.0, 3.0, 1.0, 1.0]
    assert order[:2] == farthest_first(d, "T")[0][:3][:2]


def test_shared_content_key_and_feature_map():
    from fredpipe.selection.instance_space.geometry import _fit, audit

    dates = pd.period_range("1980-01", periods=240, freq="M")
    ids = ("A", "B", "C", "T")
    t = np.arange(len(dates))
    rng = np.random.default_rng(15)
    x = np.ascontiguousarray(
        np.column_stack(
            [
                np.sin(t / 8),
                np.sin(t * np.pi / 6),
                rng.normal(size=len(t)),
                t + rng.normal(size=len(t)),
            ]
        ),
        dtype=np.float64,
    )
    key = (ids, tuple(int(d) for d in dates.asi8), x.tobytes())
    m = _fit(*key)
    assert _fit(*key) is m
    assert m.block == ("1980-01", "1999-12", 240)
    assert list(m.coordinates.index) == list(ids)
    assert np.isfinite(m.distances.to_numpy()).all()
    assert audit(m, "T")["near_2d_top5"] == nearest(m.distances, "T")
    x[0, 0] += 1.0
    assert _fit(ids, key[1], x.tobytes()) is not m
