"""Exploratory persistence checks on the archived INDPRO sample.

Run with the project Python environment. Selection uses only data up to each
cutoff. The paired experiment uses the original 2019 cutoff and a pooled
linear model with one equation per horizon, fitted to all training windows.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from pca_decomposition import _select_ranked_series, load_fredmd_vintage, score_auxiliary_series


ROOT = Path(__file__).resolve().parent
CSV = ROOT / "2026-09-md.csv"
BENCHMARK = ROOT / "fredmd_patchtst_seed_comparison.json"
OUTPUT = ROOT / "results" / "persistence"


def screen_cutoffs(protocol, original):
    """Refit at three-year intervals and compare to uniform draws of 15 series."""
    target = protocol["target"]
    rows = []
    for year in range(1998, 2023, 3):
        end = f"{year}-12"
        train = load_fredmd_vintage(CSV, through=end).loc[protocol["train_start"]:]
        scores = score_auxiliary_series(
            CSV, target, train_start=protocol["train_start"], train_end=end,
            horizons=protocol["scoring_horizons"], cv_splits=protocol["cv_splits"],
        ).scores.sort_index()
        selection = _select_ranked_series(scores, 5, 5, 5)
        acf = train.corrwith(train.shift(1))
        selected = acf.loc[selection.series].mean()
        eligible = acf.loc[scores.index].to_numpy()
        if not np.isfinite(eligible).all():
            raise ValueError(f"Undefined lag-one correlation at {end}")
        rng = np.random.default_rng(17 + year)
        draws = rng.random((20_000, len(eligible)))
        indices = np.argpartition(draws, 14, axis=1)[:, :15]
        reference = eligible[indices].mean(axis=1)
        rows.append({
            "cutoff": end, "eligible": len(scores), "target_acf1": acf[target],
            "selected_mean_acf1": selected, "random_mean_acf1": reference.mean(),
            "random_q025": np.quantile(reference, 0.025),
            "random_q975": np.quantile(reference, 0.975),
            "percent_of_random_pools_below_selected": 100 * (reference < selected).mean(),
            "selected_names": json.dumps(selection.series),
        })
        if year == 2019:
            if selection.series != original:
                raise ValueError("The 2019 refit differs from the original pool.")
            original_inputs = train, scores, acf
    return pd.DataFrame(rows), original_inputs


def matched_pairs(train, scores, acf, original, target):
    """Match on training statistics alone. Each exact pool can appear once."""
    fixed = sorted(name for name in original if scores.at[name, "idiosyncratic_score"] > 0)
    if set(fixed) != {"BAA", "S&P div yield"}:
        raise ValueError("Expected the original two LASSO picks.")
    ranked = scores[scores.idiosyncratic_score.eq(0)].nlargest(40, "common_score")
    names = np.array([*ranked.index, *fixed])
    correlations = train[names].corr().abs().to_numpy()
    rng = np.random.default_rng(7253)
    draws = []
    for _ in range(10):
        common = np.argpartition(rng.random((10_000, 40)), 12, axis=1)[:, :13]
        draws.append(np.column_stack([np.sort(common, axis=1), np.tile([40, 41], (len(common), 1))]))
    pools = np.unique(np.vstack(draws), axis=0)
    mean_acf = acf.loc[names].to_numpy()[pools].mean(axis=1)
    near_target = np.abs(mean_acf - acf[target]) <= 0.025
    near_original = np.abs(mean_acf - acf.loc[original].mean()) <= 0.025
    keep = near_target | near_original
    pools, mean_acf = pools[keep], mean_acf[keep]
    low = np.flatnonzero(near_target[keep])
    high = np.flatnonzero(near_original[keep])
    i, j = np.triu_indices(15, 1)
    redundancy = correlations[pools[:, i], pools[:, j]].mean(axis=1)
    common_scores = scores.loc[names, "common_score"].to_numpy()[pools]
    relevance = common_scores.mean(axis=1)
    features = np.column_stack([redundancy / 0.005, relevance / 0.001])
    tree = cKDTree(features[high])

    # Also constrain the mean absolute difference at corresponding common ranks.
    matches = []
    for first in low:
        candidates = high[tree.query_ball_point(features[first], r=1, p=np.inf)]
        differences = np.abs(common_scores[first, :13] - common_scores[candidates, :13]).mean(axis=1)
        costs = differences / 0.01 + np.linalg.norm(features[first] - features[candidates], axis=1)
        matches.extend((cost, first, other) for cost, other, diff in
                       zip(costs, candidates, differences) if diff <= 0.01)

    used = set()
    rows = []
    for _, first, second in sorted(matches):
        if first in used or second in used:
            continue
        pair_id = 1 + len(rows) // 2
        for label, k in (("target_like", first), ("higher", second)):
            used.add(k)
            rows.append({
                "pair": pair_id, "group": label, "mean_acf1": mean_acf[k],
                "mean_absolute_correlation": redundancy[k], "mean_common_score": relevance[k],
                "series": names[pools[k]].tolist(),
            })
        if pair_id == 100:
            return rows
    raise ValueError("Could not form 100 pairs with the specified matching tolerances.")


def linear_pilot(protocol, pairs):
    """Fit a shared 24-lag regression with 40% target and 60% auxiliary weight."""
    target = protocol["target"]
    history, horizon = protocol["lookback"], protocol["horizon"]
    names = [target, *sorted({name for pool in pairs for name in pool["series"]})]
    panel = load_fredmd_vintage(CSV, through=protocol["test_end"]).loc[protocol["train_start"]:, names]
    train = panel.loc[:protocol["train_end"]]
    means, scales = train.mean(), train.std(ddof=0)
    z = (panel - means) / scales
    window_size = history + horizon
    stats = {}
    for name in names:
        windows = np.lib.stride_tricks.sliding_window_view(z[name].values[:len(train)], window_size)
        x = np.column_stack([np.ones(len(windows)), windows[:, :history]])
        stats[name] = x.T @ np.column_stack([x, windows[:, history:]]) / len(x)

    # Only target history is used when forecasting. The full three-month
    # response must fall in the same evaluation period.
    y_windows = np.lib.stride_tricks.sliding_window_view(z[target].values, window_size)
    first, last = panel.index[history:1-horizon], panel.index[window_size-1:]
    eval_windows = {}
    for split, start, end in [
        ("validation", protocol["train_end"], protocol["validation_end"]),
        ("test", protocol["validation_end"], protocol["test_end"]),
    ]:
        rows = y_windows[(first > pd.Timestamp(start)) & (last <= pd.Timestamp(end))]
        if len(rows) != 34:
            raise ValueError(f"Unexpected number of {split} forecast windows.")
        eval_windows[split] = (
            np.column_stack([np.ones(len(rows)), rows[:, :history]]),
            means[target] + rows[:, history:] * scales[target],
        )
    target_weight = protocol["target_updates"] / (protocol["target_updates"] + protocol["auxiliary_updates"])
    for pool in pairs:
        aux = np.mean([stats[name] for name in pool["series"]], axis=0)
        combined = target_weight * stats[target] + (1 - target_weight) * aux
        coefficients = np.linalg.solve(combined[:, :history+1], combined[:, history+1:])
        pool["one_step_latest_month_coefficient"] = coefficients[-1, 0]
        for split, (x, truth) in eval_windows.items():
            forecast = means[target] + x @ coefficients * scales[target]
            error = forecast - truth
            pool[f"{split}_mse"] = np.mean(error**2)
            pool[f"{split}_mae"] = np.mean(np.abs(error))
            pool[f"{split}_forecast_rms"] = np.sqrt(np.mean(forecast**2))
    table = pd.DataFrame(pairs)
    table["series"] = table["series"].map(json.dumps)
    return table


def main():
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    protocol = benchmark["protocol"]
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != protocol["dataset"]["sha256"]:
        raise ValueError("Expected the archived September 2026 FRED-MD vintage.")
    original = next(row["auxiliary_series"] for row in benchmark["runs"][0]["results"]
                    if row["condition"] == "selected")
    with threadpool_limits(limits=1):
        screening, inputs = screen_cutoffs(protocol, original)
        pairs = matched_pairs(*inputs, original, protocol["target"])
        results = linear_pilot(protocol, pairs)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    screening.to_csv(OUTPUT / "persistence_by_cutoff.csv", index=False)
    results.to_csv(OUTPUT / "matched_linear_pilot.csv", index=False)
    print(screening.drop(columns="selected_names").round(4).to_string(index=False))
    means = results.drop(columns=["pair", "series"]).groupby("group").mean().T
    print(means.to_string(float_format=lambda value: f"{value:.9f}"))
    for metric in ("validation_mse", "validation_mae", "test_mse", "test_mae"):
        by_pair = results.pivot(index="pair", columns="group", values=metric)
        wins = (by_pair["target_like"] < by_pair["higher"]).sum()
        gap = 100 * (means.at[metric, "higher"] / means.at[metric, "target_like"] - 1)
        print(f"{metric}  higher vs target-like {gap:+.2f}%  target-like wins {wins} of {len(by_pair)}")


if __name__ == "__main__":
    main()
