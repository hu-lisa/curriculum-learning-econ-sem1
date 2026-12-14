"""Plot training-period redundancy against the saved PatchTST forecast errors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

from pca_decomposition import load_fredmd_vintage


HERE = Path(__file__).resolve().parent
METRICS = ("validation_mse", "validation_mae", "test_mse", "test_mae")
SEED_COLORS = ("#0072B2", "#D55E00", "#007F62", "#7B4FA3", "#8A6700")


def load_sweep(folder: Path) -> dict:
    """Read completed BasicTS cap fits, validating them like ratio runs."""
    seeds = list(range(5))
    protocol = json.loads((folder/"fits/0/settings.json").read_text())["protocol"]
    def read(seed, label):
        data = json.loads((folder/f"fits/{seed}/000_{label}.json").read_text())
        if data["seed"] != seed or data["condition"] != label:
            raise ValueError("Sweep file does not match its condition and seed")
        data["auxiliary_series"] = data.pop("pool")
        # Score all 34 origins equally, including the final batch of two.
        for key in METRICS:
            split, metric = key.split("_")
            data[key] = data[f"{split}_origin_{metric}"]
        return data
    variants = {}
    for label in ["unrestricted", *[f"cap_{k}" for k in range(90,39,-10)]]:
        runs = [dict(seed=s,selected=read(s,label),random=read(s,"random")) for s in seeds]
        variants[label] = dict(auxiliary_series=runs[0]["selected"]["auxiliary_series"],runs=runs)
    return dict(protocol=protocol,seeds=seeds,variants=variants,unique_pools=len(variants))


def collect_runs(benchmark: dict) -> list[dict]:
    """Keep each selected pool's runs and one copy of each shared random control."""
    protocol = benchmark["protocol"]
    expected_seeds = set(benchmark["seeds"])
    expected_updates = protocol["target_updates"] + protocol["auxiliary_updates"]
    selected_runs = []
    random_runs = {}
    selected_pools = set()

    def make_row(seed: int, pool: str, pool_type: str, run: dict) -> dict:
        names = sorted(run["auxiliary_series"])
        if len(set(names)) != len(names) or len(names) != protocol["pool_size"]:
            raise ValueError(f"Unexpected auxiliary pool size or duplicated series for {pool}.")
        if protocol["target"] in names or run["optimizer_updates"] != expected_updates:
            raise ValueError(f"Invalid target or optimizer budget for {pool}, seed {seed}.")
        if any(run[key] != protocol[key] for key in ("target_updates", "auxiliary_updates")):
            raise ValueError(f"Batch budgets differ from the benchmark for {pool}, seed {seed}.")
        metrics = {metric: float(run[metric]) for metric in METRICS}
        if any(not np.isfinite(value) or value < 0 for value in metrics.values()):
            raise ValueError(f"Invalid saved forecast metric for {pool}, seed {seed}.")
        return {
            "seed": seed, "pool": pool, "pool_type": pool_type,
            "auxiliary_series": json.dumps(names), **metrics,
        }

    for pool, variant in benchmark["variants"].items():
        members = tuple(sorted(variant["auxiliary_series"]))
        if members in selected_pools:
            raise ValueError(f"The saved ratio comparison repeats the same selected pool at {pool}.")
        selected_pools.add(members)
        seeds = [run["seed"] for run in variant["runs"]]
        if set(seeds) != expected_seeds or len(seeds) != len(expected_seeds):
            raise ValueError(f"The seed list for {pool} differs from the benchmark.")
        for run in variant["runs"]:
            seed = run["seed"]
            if tuple(sorted(run["selected"]["auxiliary_series"])) != members:
                raise ValueError(f"Selected pool {pool} changes membership at seed {seed}.")
            selected_runs.append(make_row(seed, pool, "selected", run["selected"]))
            random = make_row(seed, f"Random seed {seed}", "random", run["random"])
            if random_runs.setdefault(seed, random) != random:
                raise ValueError(f"Random control for seed {seed} differs across ratios.")
    if len(selected_pools) != benchmark["unique_pools"]:
        raise ValueError("Selected pool count differs from the saved ratio comparison.")
    return selected_runs + list(random_runs.values())


def measure_runs(csv_path: Path, benchmark: dict) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Compute pairwise correlations only on the transformed benchmark training rows."""
    protocol = benchmark["protocol"]
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != protocol["dataset"]["sha256"]:
        raise ValueError("The FRED-MD CSV does not match the saved benchmark's checksum.")

    rows = collect_runs(benchmark)
    pools = {tuple(json.loads(row["auxiliary_series"])) for row in rows}
    names = sorted({name for pool in pools for name in pool})
    months = pd.date_range(protocol["train_start"], protocol["train_end"], freq="MS")
    training = load_fredmd_vintage(csv_path, through=protocol["train_end"])
    training = training.reindex(index=months, columns=names)
    if not np.isfinite(training.to_numpy()).all() or (training.std(ddof=0) == 0).any():
        raise ValueError("Some plotted series have incomplete or constant training histories.")

    absolute_corr = training.corr().abs()
    pair_indices = np.triu_indices(protocol["pool_size"], k=1)
    correlations = {
        pool: float(absolute_corr.loc[list(pool), list(pool)].to_numpy()[pair_indices].mean())
        for pool in pools
    }
    for row in rows:
        row["mean_absolute_correlation"] = correlations[tuple(json.loads(row["auxiliary_series"]))]
    frame = pd.DataFrame(rows).sort_values(["pool_type", "mean_absolute_correlation", "seed"])
    return frame, months


def plot_errors(frame: pd.DataFrame, months: pd.DatetimeIndex, protocol: dict, split: str, output: Path) -> None:
    figure = Figure(figsize=(12.4, 6.1), facecolor="white")
    axes = figure.subplots(1, 2, sharex=True)
    figure.subplots_adjust(left=0.085, right=0.982, top=0.788, bottom=0.237, wspace=0.21)

    selected = frame[frame["pool_type"] == "selected"]
    random = frame[frame["pool_type"] == "random"]
    seeds = sorted(frame["seed"].unique())
    colors = {seed: SEED_COLORS[index % len(SEED_COLORS)] for index, seed in enumerate(seeds)}
    x_min = frame["mean_absolute_correlation"].min()
    x_max = frame["mean_absolute_correlation"].max()
    x_padding = 0.10 * (x_max - x_min)

    for axis, statistic in zip(axes, ("mse", "mae")):
        metric = f"{split}_{statistic}"
        scaled = 1000 * frame[metric]
        span = scaled.max() - scaled.min()
        axis.set_ylim(scaled.min() - 0.09 * span, scaled.max() + 0.26 * span)
        axis.set_xlim(max(0, x_min - x_padding), min(1, x_max + x_padding))
        axis.set_title(f"{split.capitalize()} {statistic.upper()}", loc="left",
                       fontsize=14, fontweight="bold", color="#142436", pad=11)
        axis.set_ylabel(r"Forecast error ($\times 10^{-3}$)", fontsize=10, color="#34465A")
        axis.xaxis.set_major_locator(MultipleLocator(0.1))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(axis="y", color="#E2E8EF", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors="#34465A", labelsize=9, length=0, pad=6)
        axis.spines[["top", "right"]].set_visible(False)
        for name in ("left", "bottom"):
            axis.spines[name].set_color("#B9C6D3")

        for seed, series in selected.groupby("seed"):
            axis.plot(
                series["mean_absolute_correlation"], 1000 * series[metric],
                color=colors[seed], linewidth=1.2, alpha=0.8,
                marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.5,
            )
        for seed, series in random.groupby("seed"):
            axis.scatter(
                series["mean_absolute_correlation"], 1000 * series[metric],
                marker="D", s=48, color=colors[seed], edgecolor="white", linewidth=0.6, zorder=4,
            )
        means = selected.groupby("mean_absolute_correlation")[metric].mean()
        axis.plot(means.index, 1000 * means, linestyle="none", marker="_", markersize=13,
                  markeredgewidth=2.0, color="#142436", zorder=5)

        for group, label in ((random, "RANDOM POOLS"), (selected, "SELECTED POOLS")):
            midpoint = (group["mean_absolute_correlation"].min() + group["mean_absolute_correlation"].max()) / 2
            axis.text(midpoint, 0.942, label, transform=axis.get_xaxis_transform(), ha="center",
                      va="top", color="#536579", fontsize=8, fontweight="bold")
        if "unrestricted" in set(selected.pool):
            for name, pool in selected.groupby("pool"):
                x = pool.mean_absolute_correlation.iloc[0]
                cap = "None" if name=="unrestricted" else "."+name[-2:]
                axis.text(x, .825, cap, ha="center", va="center", fontsize=8, color="#142436",
                          transform=axis.get_xaxis_transform())

    figure.text(0.085, 0.942, f"Auxiliary redundancy and {protocol['target']} forecast error",
                fontsize=21, fontweight="bold", color="#142436")
    figure.text(
        0.085, 0.893,
        f"PatchTST   /   {selected['pool'].nunique()} selected pools   /   "
        f"{len(random)} random pools   /   {len(seeds)} training seeds"
        + ("   /   Labels show correlation caps" if "unrestricted" in set(selected.pool) else ""),
        fontsize=10.5, color="#536579",
    )
    figure.supxlabel("Mean absolute Pearson correlation among auxiliary series",
                     x=0.53, y=0.160, fontsize=11, color="#142436")

    handles = [
        Line2D([], [], color=colors[seed], marker="o", linewidth=1.2, markersize=5, label=f"Seed {seed}")
        for seed in seeds
    ]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.101),
                  ncol=len(seeds), fontsize=9, frameon=False)
    figure.text(
        0.085, 0.065,
        "Diamonds show random pools. Lines connect selected pools within each seed. Dark bars mark selected-pool means.",
        fontsize=9, color="#34465A",
    )
    figure.text(
        0.085, 0.032,
        f"Correlation uses {len(months)} transformed training months "
        f"({months[0]:%b %Y}–{months[-1]:%b %Y}). Lower forecast error is better.",
        fontsize=9, color="#536579",
    )
    figure.savefig(output, dpi=180, backend="agg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=HERE / "2026-09-md.csv")
    parser.add_argument("--benchmark", type=Path, default=HERE / "fredmd_patchtst_ratio_comparison.json")
    parser.add_argument("--sweep", type=Path, help="Use the completed PatchTST results directory")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()

    try:
        benchmark = load_sweep(args.sweep) if args.sweep else json.loads(args.benchmark.read_text(encoding="utf-8"))
        frame, months = measure_runs(args.csv, benchmark)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    args.output_dir = args.output_dir or args.sweep or HERE / "results" / "forecast_error_plot"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = args.output_dir / f"redundancy_vs_{args.split}_error.png"
    plot_errors(frame, months, benchmark["protocol"], args.split, figure)
    frame.to_csv(args.output_dir / "redundancy_forecast_runs.csv", index=False)
    print(f"Plotted {len(frame)} saved pool–seed runs in {figure.resolve()}")
    columns = ["mean_absolute_correlation", f"{args.split}_mse", f"{args.split}_mae"]
    averages = frame[frame["pool_type"] == "selected"].groupby("pool")[columns].mean()
    averages.loc["Random mean"] = frame[frame["pool_type"] == "random"][columns].mean()
    print(averages.sort_values("mean_absolute_correlation").to_string())


if __name__ == "__main__":
    main()
