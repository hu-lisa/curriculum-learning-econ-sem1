"""Selection-only artifacts, including both declared top-five memberships."""

from __future__ import annotations

import json
from pathlib import Path

from .geometry import audit, farthest_first, nearest


def write_artifacts(m, inp, result, out_dir: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "features": m.features,
        "feature_scaling": m.scaling,
        "standardized_features": m.standardized,
        "pca_loadings": m.loadings,
        "pca_variance": m.variance,
        "coordinates": m.coordinates,
        "pairwise_pca2_distances": m.distances,
        "pairwise_full_distances": m.full_distances,
    }
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index_label="id")
    near = nearest(m.distances, inp.target)
    cover, marginal = farthest_first(m.distances, inp.target)
    coords = m.coordinates.join(
        inp.metadata.reindex(m.coordinates.index)[["group_id", "group_name"]]
    )
    coords["near_rank"] = coords.index.map({s: i for i, s in enumerate(near, 1)})
    coords["coverage_rank"] = coords.index.map({s: i for i, s in enumerate(cover, 1)})
    coords["coverage_marginal"] = coords.index.map(marginal)
    coords["distance_to_target_2d"] = m.distances[inp.target]
    coords["distance_to_target_full"] = m.full_distances[inp.target]
    coords.to_csv(out_dir / "map_memberships.csv", index_label="mnemonic")
    info = {
        "target": inp.target,
        "row_order": m.features.index.tolist(),
        "feature_order": m.features.columns.tolist(),
        "block": list(m.block),
        "feature_flags": m.flags,
        "diagnostics": result.diagnostics,
        "audit": audit(m, inp.target),
        "conventions": {
            "series_scaling": "population z score on common longest finite monthly block",
            "welch": (
                "fs=1, hann, min(128,N), half overlap, nfft=256, constant detrend, "
                "density, one-sided, mean, drop DC; normalize -sum(p*log(p)) by log(M)"
            ),
            "stl": "period=12 seasonal=13 trend=25 low_pass=13 degrees/jumps=1 robust=False inner=5 outer=0",
            "strength": "population variance ratio clipped [0,1]; denominator <=1e-12 flagged zero",
            "acf": "centered signed sample ACF at lag 1 and 12, before STL",
            "pca": "column population z scores; drop sd<=1e-12; full SVD, 2 PCs, no whitening",
        },
    }
    (out_dir / "map_metadata.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    xy = m.coordinates
    groups = coords.group_name.fillna("Unknown").astype(str)
    focus = xy.loc[[inp.target, *near[:5]]]
    margin = max(float((focus.max() - focus.min()).max()) * 0.25, 1e-6)
    x_label = f"PC1 ({m.variance.iloc[0, 1]:.1%})"
    y_label = f"PC2 ({m.variance.iloc[1, 1]:.1%})"

    def draw(field: str | None = None) -> None:
        fig = Figure(figsize=(12, 7), constrained_layout=True)
        FigureCanvasAgg(fig)
        overview, zoom = fig.subplots(ncols=2, width_ratios=[1.45, 1])
        title = field.replace("_", " ") if field else "official FRED-MD groups"
        fig.suptitle(f"Training-only instance space · {title}")
        for ax in (overview, zoom):
            if field is not None:
                points = ax.scatter(xy.PC1, xy.PC2, c=m.features[field], cmap="viridis", s=26)
            else:
                for group in sorted(groups.unique()):
                    pts = xy.loc[groups == group]
                    ax.scatter(pts.PC1, pts.PC2, s=24, label=group)
            for ids, marker, color, label in [
                (near[:5], "o", "#1665a8", "Near top five"),
                (cover[:5], "s", "#c75b12", "Coverage top five"),
            ]:
                pts = xy.loc[ids]
                ax.scatter(
                    pts.PC1,
                    pts.PC2,
                    s=85,
                    marker=marker,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.5,
                    label=label,
                )
            ax.scatter(
                *xy.loc[inp.target], marker="*", s=110, c="black", label=inp.target, zorder=5
            )
            ax.set(xlabel=x_label, ylabel=y_label, aspect="equal")

        overview.set_title("All eligible series")
        for name in cover[:5]:
            x, y = xy.loc[name]
            rightmost = x == xy.loc[cover[:5], "PC1"].max()
            overview.annotate(
                name,
                (x, y),
                xytext=(-4 if rightmost else 4, 4),
                ha="right" if rightmost else "left",
                textcoords="offset points",
                fontsize=7,
            )
        overview.legend(fontsize=7, loc="upper right")
        zoom.set(
            title=f"{inp.target} and its nearest neighbors",
            xlim=(focus.PC1.min() - margin, focus.PC1.max() + margin),
            ylim=(focus.PC2.min() - margin, focus.PC2.max() + margin),
        )
        zoom.set_xlabel(f"{x_label}\nNear in rank order: {', '.join(near[:5])}", fontsize=9)
        if field is not None:
            fig.colorbar(points, ax=[overview, zoom], label=title, shrink=0.70)
        fig.savefig(out_dir / f"map_{field or 'groups'}.png", dpi=150)
        fig.clear()

    draw()
    for field in m.features.columns:
        draw(field)
