"""Measure redundancy in the saved INDPRO benchmark's selected auxiliaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

from pca_decomposition import load_fredmd_vintage


HERE = Path(__file__).resolve().parent


def load_selected_training_data(csv_path: Path, benchmark: dict) -> tuple[pd.DataFrame, str]:
    """Reproduce the transformed training panel used for the saved selection."""
    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if sha256 != benchmark["dataset"]["sha256"]:
        raise ValueError(f"{csv_path.name} does not match the benchmark's FRED-MD vintage.")

    (selected_run,) = [run for run in benchmark["results"] if run["condition"] == "selected"]
    selected = selected_run["auxiliary_series"]
    if len(set(selected)) != len(selected) or benchmark["target"] in selected:
        raise ValueError("The benchmark must name distinct auxiliaries and exclude the target.")

    months = pd.date_range(benchmark["train_start"], benchmark["train_end"], freq="MS")
    panel = load_fredmd_vintage(csv_path, through=benchmark["train_end"])
    training = panel.reindex(index=months, columns=selected)
    incomplete = training.columns[~np.isfinite(training.to_numpy()).all(axis=0)].tolist()
    if incomplete:
        raise ValueError(f"Incomplete transformed training history for {', '.join(incomplete)}.")
    return training, sha256


def measure_redundancy(
    training: pd.DataFrame, acf_lags: int, cluster_threshold: float
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute correlation, effective rank, clusters, and ACF distances."""
    n_months, n_series = training.shape
    if n_series < 2 or not 1 <= acf_lags < n_months:
        raise ValueError("Use at least two series and between 1 and n_months - 1 ACF lags.")
    if not 0 < cluster_threshold <= 1:
        raise ValueError("The cluster threshold must be in (0, 1].")

    centered = (training - training.mean()).to_numpy(dtype=float)
    norms = np.linalg.norm(centered, axis=0)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Every selected series must have finite and varying training values.")
    normalized = centered / norms

    # The dot products of the centered, unit-length columns are Pearson r.
    corr = np.clip(normalized.T @ normalized, -1, 1)
    np.fill_diagonal(corr, 1)
    absolute_corr = np.abs(corr)
    dissimilarities = squareform(1 - absolute_corr)
    tree = linkage(dissimilarities, method="complete", optimal_ordering=True)
    cluster_ids = fcluster(tree, t=1 - cluster_threshold, criterion="distance")
    order = leaves_list(tree)

    eigenvalues = np.linalg.eigvalsh(corr).clip(min=0)
    variance_shares = eigenvalues / eigenvalues.sum()
    positive_shares = variance_shares[variance_shares > 0]
    effective_rank = np.exp(-np.dot(positive_shares, np.log(positive_shares)))

    # Normalizing the full centered series gives the usual lag-0 denominator.
    acf = np.vstack([
        (normalized[:-lag] * normalized[lag:]).sum(axis=0)
        for lag in range(1, acf_lags + 1)
    ])
    acf_profile_distances = pdist(acf.T) / np.sqrt(acf_lags)

    first, second = np.triu_indices(n_series, k=1)
    labels = training.columns.to_numpy()
    pairs = pd.DataFrame({
        "series_a": labels[first],
        "series_b": labels[second],
        "pearson_r": corr[first, second],
        "absolute_pearson_r": absolute_corr[first, second],
        "acf_profile_rmse": acf_profile_distances,
    }).sort_values(
        ["absolute_pearson_r", "series_a", "series_b"], ascending=[False, True, True]
    )

    clusters = []
    for cluster_id in dict.fromkeys(cluster_ids[order]):
        members = order[cluster_ids[order] == cluster_id]
        cluster = {"series": labels[members].tolist()}
        if len(members) > 1:
            within = absolute_corr[np.ix_(members, members)][np.triu_indices(len(members), k=1)]
            cluster["min_absolute_correlation"] = float(within.min())
            cluster["mean_absolute_correlation"] = float(within.mean())
        clusters.append(cluster)

    summary = {
        "months": n_months,
        "selected_series": labels.tolist(),
        "pair_count": len(pairs),
        "mean_absolute_correlation": float(pairs["absolute_pearson_r"].mean()),
        "median_absolute_correlation": float(pairs["absolute_pearson_r"].median()),
        "effective_rank": float(effective_rank),
        "pc1_explained_variance_ratio": float(variance_shares[-1]),
        "cluster_method": "complete linkage on 1 - absolute Pearson correlation",
        "cluster_min_absolute_correlation": cluster_threshold,
        "clusters": clusters,
        "acf_lags": acf_lags,
        "mean_acf_profile_rmse": float(pairs["acf_profile_rmse"].mean()),
        "strongest_correlation_pairs": pairs.head(5).to_dict(orient="records"),
        "closest_acf_pairs": pairs.nsmallest(5, "acf_profile_rmse").to_dict(orient="records"),
    }
    names = labels[order]
    correlations = pd.DataFrame(corr[np.ix_(order, order)], index=names, columns=names)
    autocorrelations = pd.DataFrame(
        acf[:, order], index=pd.RangeIndex(1, acf_lags + 1, name="lag_months"), columns=names
    )
    return summary, correlations, pairs, autocorrelations


def plot_correlations(correlations: pd.DataFrame, summary: dict, output: Path) -> None:
    names = correlations.columns.tolist()
    figure = Figure(figsize=(11.5, 10.0), facecolor="white")
    axis = figure.subplots()
    figure.subplots_adjust(left=0.17, right=0.88, bottom=0.16, top=0.86)
    image = axis.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right", rotation_mode="anchor")
    axis.set_yticks(range(len(names)), names)
    axis.tick_params(length=0, labelsize=9, pad=5)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for (row, col), value in np.ndenumerate(correlations.to_numpy()):
        axis.text(
            col, row, f"{value:.2f}" if abs(value) >= 0.005 else "0.00",
            ha="center", va="center", fontsize=7.5,
            color="white" if abs(value) > 0.70 else "#17212b",
        )

    offset = 0
    for cluster in summary["clusters"]:
        size = len(cluster["series"])
        if size > 1:
            axis.add_patch(Rectangle(
                (offset - 0.5, offset - 0.5), size, size,
                fill=False, edgecolor="#17212b", linewidth=1.4, clip_on=False
            ))
        offset += size

    colorbar = figure.colorbar(image, ax=axis, fraction=0.045, pad=0.05, shrink=0.84)
    colorbar.set_label("Pearson r")
    start = pd.Timestamp(summary["train_start"]).strftime("%b %Y")
    end = pd.Timestamp(summary["train_end"]).strftime("%b %Y")
    figure.text(0.17, 0.949, f"Correlation among the {len(names)} selected auxiliaries",
                fontsize=19, fontweight="bold", color="#17212b")
    figure.text(
        0.17, 0.908,
        f"{summary['target']}  ·  {start}–{end}  ·  {summary['months']} months"
        f"  ·  Mean |r| = {summary['mean_absolute_correlation']:.3f}",
        fontsize=11, color="#405266",
    )
    figure.text(
        0.17, 0.047,
        f"Boxes group series with all pairwise |r| ≥ {summary['cluster_min_absolute_correlation']:.2f}.",
        fontsize=10, color="#405266",
    )
    figure.savefig(output, dpi=180, backend="agg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "2026-09-md.csv",
                        help="FRED-MD CSV matching the vintage checksum in the benchmark")
    parser.add_argument("--benchmark", type=Path, default=HERE / "fredmd_patchtst_benchmark.json",
                        help="saved run containing the selection and training dates")
    parser.add_argument("--output-dir", type=Path, default=HERE / "results",
                        help="folder for the heatmap, summary, and diagnostic tables")
    parser.add_argument("--acf-lags", type=int, help="maximum ACF lag (default: benchmark lookback)")
    parser.add_argument("--cluster-threshold", type=float, default=0.70,
                        help="minimum within-cluster absolute correlation (default: 0.70)")
    args = parser.parse_args()

    try:
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        training, sha256 = load_selected_training_data(args.csv, benchmark)
        acf_lags = benchmark["lookback"] if args.acf_lags is None else args.acf_lags
        summary, correlations, pairs, acfs = measure_redundancy(
            training, acf_lags, args.cluster_threshold
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    summary = {
        "target": benchmark["target"],
        "training_series_source": args.benchmark.name,
        "fredmd_vintage": benchmark["dataset"]["vintage"],
        "fredmd_sha256": sha256,
        "train_start": benchmark["train_start"],
        "train_end": benchmark["train_end"],
        **summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as staging:
        stage = Path(staging)
        correlations.to_csv(stage / "correlations.csv", index_label="series")
        pairs.to_csv(stage / "pairwise_redundancy.csv", index=False)
        acfs.to_csv(stage / "autocorrelations.csv")
        (stage / "redundancy_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        plot_correlations(correlations, summary, stage / "correlation_heatmap.png")
        for path in stage.iterdir():
            path.replace(args.output_dir / path.name)

    print(
        f"{len(summary['selected_series'])} series, "
        f"{summary['months']} months, {summary['pair_count']} pairs"
    )
    print(f"Mean |r| = {summary['mean_absolute_correlation']:.4f}")
    print(f"Effective rank = {summary['effective_rank']:.2f}")
    print(f"Variance explained by PC1 = {summary['pc1_explained_variance_ratio']:.1%}")
    print(f"Mean ACF profile RMSE = {summary['mean_acf_profile_rmse']:.4f}")
    print(f"Results written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
