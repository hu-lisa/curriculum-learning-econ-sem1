"""DTW experiment v1, Q1 runner: build the matrices, run the tests, write tables, plots, summary.

Used by ``scripts/q1_group_alignment.py``. See :mod:`fredpipe.analysis.alignment` for the
statistics and docs/experiments/dtw-v1.md (rows A1, A4, B8, E1–E7) for the design.
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from pathlib import Path

import pandas as pd

from fredpipe.analysis import alignment as al
from fredpipe.analysis.markdown import md_table
from fredpipe.analysis.plots import group_label, plot_distance_heatmap, plot_enrichment_by_group
from fredpipe.config import ExperimentConfig, load_config
from fredpipe.utils.hashing import to_jsonable

log = logging.getLogger("fredpipe.analysis.q1")

SUMMARY_NAME = "dtw_q1_summary.md"
DEFAULT_KS = (5, 10, 20)  # E2
DEFAULT_N_PERM = 10_000  # E3
DEFAULT_SEED = 0
MEASURES = ("dtw", "correlation")


def indicator_roles_path(cfg: ExperimentConfig) -> Path:
    """``indicator_roles.csv`` sits next to the series metadata file."""
    return Path(cfg.data.metadata).parent / "indicator_roles.csv"


def load_indicator_roles(path: Path, vintage_columns: list[str]) -> pd.DataFrame:
    """Read the E7(ii) roles table and check each mnemonic against the vintage.

    Adds ``in_vintage``; a mnemonic missing from the vintage is logged as a warning and simply
    cannot appear in a pair (tests/test_data_files.py checks the committed list against the
    committed vintage).
    """
    roles = pd.read_csv(path, dtype=str)
    if list(roles.columns) != ["mnemonic", "role", "source"]:
        raise ValueError(f"{path}: columns must be mnemonic, role, source")
    roles["in_vintage"] = roles["mnemonic"].isin(vintage_columns)
    missing = sorted(roles.loc[~roles["in_vintage"], "mnemonic"])
    if missing:
        log.warning("%s: not in the vintage: %s", path, missing)
    return roles


def run_q1(
    config_path: str | Path,
    out_dir: str | Path,
    *,
    n_perm: int = DEFAULT_N_PERM,
    ks: tuple[int, ...] | list[int] = DEFAULT_KS,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Run Q1 for the experiment in ``config_path`` and write every output into ``out_dir``.

    The panel is built once (first target of the config; the surviving series do not depend on
    the target under ``candidates.rule: all``) and cut to training months before any distance
    is computed. Returns the manifest that is also written to ``q1_manifest.json``.
    """
    from fredpipe.data.load import load_metadata, load_vintage
    from fredpipe.data.panel import build_panel
    from fredpipe.selection.base import make_selection_input

    t0 = time.time()
    cfg = load_config(config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vintage = load_vintage(cfg.data.vintage)
    metadata = load_metadata(cfg.data.metadata)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel, _ = build_panel(vintage, metadata, cfg.data, cfg.cleaning, cfg.data.targets[0])
    inp = make_selection_input(panel, seed=0)
    series = [inp.target, *inp.candidates]
    meta = inp.metadata
    dtw_params = cfg.selection.params_for("dtw")
    log.info("Q1: %d series, training %s..%s", len(series), inp.train_start, inp.train_end)

    mats = {"dtw": al.dtw_matrix(inp, dtw_params), "correlation": al.correlation_matrix(inp)}
    mats["dtw"].distance.rename_axis("mnemonic").to_csv(out / "dtw_matrix.csv")
    mats["dtw"].lag.rename_axis("mnemonic").to_csv(out / "dtw_lag_matrix.csv")
    mats["correlation"].distance.rename_axis("mnemonic").to_csv(out / "corr_matrix.csv")

    groups = meta.loc[series, "group_id"].astype(int)
    labelings = {"group": groups, "trend_type": al.trend_labels(meta, series)}
    stats = []
    for measure, m in mats.items():
        for lname, labels in labelings.items():
            t = al.alignment_tests(m.distance, labels, list(ks), n_perm, seed)
            t.insert(0, "labels", lname)
            t.insert(0, "measure", measure)
            stats.append(t)
    stats_df = pd.concat(stats, ignore_index=True)
    stats_df["group"] = stats_df["group"].astype(str)
    stats_df.to_csv(out / "alignment_stats.csv", index=False)

    tables, pairs, overlap = {}, {}, {}
    vcols = list(vintage.levels.columns)
    roles = load_indicator_roles(indicator_roles_path(cfg), vcols)
    for measure, m in mats.items():
        counts, shares = al.nn_group_table(m.distance, groups)
        tables[measure] = (counts, shares)
        sfx = "" if measure == "dtw" else "_corr"
        counts.to_csv(out / f"nn_group_counts{sfx}.csv")
        shares.to_csv(out / f"nn_group_shares{sfx}.csv")
        pairs[measure] = al.cross_group_pairs(m.distance, meta, mats["dtw"].lag)
        pairs[measure].to_csv(out / f"cross_group_pairs{sfx}.csv", index=False)
        overlap[measure] = al.indicator_overlap(pairs[measure], roles, series)
        overlap[measure].insert(0, "measure", measure)
    overlap_df = pd.concat(overlap.values(), ignore_index=True)
    overlap_df.to_csv(out / "indicator_overlap.csv", index=False)

    plot_distance_heatmap(
        mats["dtw"].distance, groups,
        f"DTW distance, {len(series)} series, training {inp.train_start}–{inp.train_end}",
        out / "dtw_matrix_heatmap.png",
    )  # fmt: skip
    group_stats = {
        f"{'DTW' if k == 'dtw' else 'Correlation (1 − |ρ|)'}": stats_df[
            (stats_df.measure == k) & (stats_df["labels"] == "group")
        ]
        for k in MEASURES
    }
    plot_enrichment_by_group(group_stats, sorted(ks), out / "enrichment_by_group.png")

    roles_status = roles.assign(
        kept=roles["mnemonic"].isin(series),
        group=[
            group_label(metadata.at[m, "group_id"]) if m in metadata.index else ""
            for m in roles["mnemonic"]
        ],
    )
    manifest = {
        "experiment": cfg.name,
        "config": str(config_path),
        "design": "analysis rules: docs/experiments/dtw-v1.md (follow-ups such as dtw-v1t.md keep them)",
        "vintage": cfg.data.vintage,
        "vintage_sha256": vintage.sha256,
        "train": [str(inp.train_start), str(inp.train_end)],
        "n_series": len(series),
        "series": series,
        "dropped_by_cleaning": panel.dropped.to_dict(orient="records"),
        "dtw_params": dtw_params,
        "correlation": {"view": "transformed", "distance": "1 - |rho|"},
        "n_perm": int(n_perm),
        "seed": int(seed),
        "ks": sorted(int(k) for k in ks),
        "symmetry": {
            m: {"max_asymmetry": v.max_asymmetry, "pair": v.max_asymmetry_pair}
            for m, v in mats.items()
        },
        "indicator_roles": str(indicator_roles_path(cfg)),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out / "q1_manifest.json").write_text(json.dumps(to_jsonable(manifest), indent=2))
    (out / SUMMARY_NAME).write_text(
        _summary(manifest, stats_df, tables, pairs, overlap_df, roles_status, panel.dropped)
    )
    return manifest


# ---------------------------------------------------------------------------- summary


def _overall(stats_df: pd.DataFrame, labels: str) -> pd.DataFrame:
    t = stats_df[(stats_df["labels"] == labels) & (stats_df["group"] == "all")]
    t = t[
        [
            "measure",
            "statistic",
            "k",
            "alternative",
            "observed",
            "perm_mean",
            "perm_sd",
            "p_value",
            "random_share",
        ]
    ]
    return t.reset_index(drop=True)


def _per_group(stats_df: pd.DataFrame, measure: str, labels: str, ks: list[int]) -> pd.DataFrame:
    t = stats_df[
        (stats_df.measure == measure) & (stats_df["labels"] == labels) & (stats_df.group != "all")
    ]
    rows = {}
    for (stat, k), part in t.groupby(["statistic", "k"], sort=False):
        tag = "nn" if stat == "nn_agreement" else f"k{k}"
        for _, r in part.iterrows():
            row = rows.setdefault(r["group"], {"n": r["n_series"]})
            row[f"{tag} obs"] = r["observed"]
            row[f"{tag} perm"] = r["perm_mean"]
            row[f"{tag} p"] = r["p_value"]
    df = pd.DataFrame.from_dict(rows, orient="index")
    if labels == "group":
        df.index = [group_label(g) for g in df.index]
    return df.rename_axis(labels)


def _pairs_table(p: pd.DataFrame) -> pd.DataFrame:
    t = p.copy()
    t["series_group"] = t["series_group"].map(group_label)
    t["neighbour_group"] = t["neighbour_group"].map(group_label)
    return t[
        [
            "series",
            "series_group",
            "neighbour",
            "neighbour_group",
            "distance",
            "dtw_avg_lag",
            "mutual",
        ]
    ]


def _nn_table(counts: pd.DataFrame, shares: pd.DataFrame, digits: int) -> tuple[str, str]:
    def relabel(df):
        df = df.copy()
        df.index = [group_label(g) for g in df.index]
        df.columns = [str(c) for c in df.columns]
        return df.rename_axis("series group \\ NN group")

    return md_table(relabel(counts), index=True), md_table(relabel(shares), digits, index=True)


def _summary(manifest, stats_df, tables, pairs, overlap_df, roles_status, dropped) -> str:
    ks = manifest["ks"]
    sym = manifest["symmetry"]
    L = [
        f"# DTW experiment {manifest['experiment']}: Q1 group alignment",
        "",
        "Analysis rules: `docs/experiments/dtw-v1.md` rows A1, A4, B8, E1–E7 (DTW follow-ups such "
        "as dtw-v1t.md keep them; the config header names the experiment's design). DTW view: "
        f"{manifest['dtw_params']['view']}. Training months only. "
        "Tables only; no interpretation.",
        "",
        "## Setup",
        "",
        md_table(
            pd.DataFrame(
                [
                    ("experiment config", manifest["config"]),
                    (
                        "vintage",
                        f"{manifest['vintage']} (sha256 {manifest['vintage_sha256'][:12]}…)",
                    ),
                    ("training months", " to ".join(manifest["train"])),
                    ("series after cleaning", manifest["n_series"]),
                    ("dropped by cleaning", len(manifest["dropped_by_cleaning"])),
                    (
                        "DTW",
                        ", ".join(
                            f"{k}={v}"
                            for k, v in manifest["dtw_params"].items()
                            if k != "save_paths_top_n"
                        ),
                    ),
                    ("correlation distance", "1 − |Pearson ρ|, transformed view"),
                    (
                        "permutations",
                        f"{manifest['n_perm']} (seed {manifest['seed']}; labels "
                        "shuffled, group sizes kept)",
                    ),
                    ("k for enrichment", ", ".join(str(k) for k in ks)),
                    (
                        "largest DTW asymmetry |d(a,b) − d(b,a)|",
                        f"{sym['dtw']['max_asymmetry']:.3g} {sym['dtw']['pair'] or ''}",
                    ),
                    (
                        "largest correlation asymmetry",
                        f"{sym['correlation']['max_asymmetry']:.3g} {sym['correlation']['pair'] or ''}",
                    ),
                ],
                columns=["item", "value"],
            )
        ),
        "",
        "Statistics: `own_group_share` (a) = share of the k nearest in the series' own group, "
        "mean over series; `within_between_ratio` (b) = mean within-group distance / mean "
        "between-group distance; `nn_agreement` (c) = share of series whose nearest series is in "
        "its own group. p = one-sided permutation p-value, (1 + #null at least as extreme) / "
        "(n_perm + 1); `alternative` gives the direction. `random_share` = (n_g − 1)/(n − 1) "
        "averaged over series.",
        "",
    ]
    for labels, title in (
        ("group", "FRED-MD groups (E2, E3)"),
        ("trend_type", "Trend type from tcode (E7 i)"),
    ):
        L += [f"## {title}", "", "### All series", "", md_table(_overall(stats_df, labels)), ""]
        for measure in MEASURES:
            L += [
                f"### Per label: {measure}",
                "",
                md_table(_per_group(stats_df, measure, labels, ks), index=True),
                "",
            ]
    L += ["## Nearest-neighbour group table (E6)", ""]
    for measure in MEASURES:
        counts, shares = tables[measure]
        c, s = _nn_table(counts, shares, 3)
        L += [f"### {measure}: counts", "", c, "", f"### {measure}: row shares", "", s, ""]
    L += [
        "## Cross-group nearest pairs (E6)",
        "",
        "`dtw_avg_lag` > 0: the neighbour leads the series (months, average along the DTW "
        "path). `mutual`: each is the other's nearest series. Full lists with descriptions: "
        "`cross_group_pairs.csv`, `cross_group_pairs_corr.csv`.",
        "",
    ]
    for measure in MEASURES:
        L += [
            f"### {measure} ({len(pairs[measure])} series)",
            "",
            md_table(_pairs_table(pairs[measure])),
            "",
        ]
    L += [
        "## Leading and coincident indicators in cross-group pairs (E7 ii)",
        "",
        "Pairs counted once (unordered). Expected share for a random pair of distinct series: "
        "1 − ((n − m)/n)((n − m − 1)/(n − 1)), m = indicators kept.",
        "",
        md_table(overlap_df),
        "",
        "### Indicator list (`data/metadata/indicator_roles.csv`)",
        "",
        md_table(roles_status[["mnemonic", "role", "group", "in_vintage", "kept", "source"]]),
        "",
    ]
    L += ["## Dropped by cleaning", ""]
    L += [md_table(dropped) if len(dropped) else "None.", ""]
    L += [
        "## Files",
        "",
        "`dtw_matrix.csv`, `dtw_lag_matrix.csv` (row = target, column = candidate, positive = "
        "column leads), `corr_matrix.csv`, `alignment_stats.csv`, `nn_group_counts*.csv`, "
        "`nn_group_shares*.csv`, `cross_group_pairs*.csv`, `indicator_overlap.csv`, "
        "`dtw_matrix_heatmap.png`, `enrichment_by_group.png`, `q1_manifest.json`.",
        "",
    ]
    return "\n".join(L)
