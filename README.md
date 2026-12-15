# fredpipe: a shared pipeline for testing "which series should we train with?"

**For:** VIP team members, and the AI assistants they use to extend this repo.
**Status:** pipeline as on `main`, 2026-12-15. Exact interfaces and file formats are in [`docs/SPEC.md`](docs/SPEC.md) (v1.3). Every choice the spec left open, and every place BasicTS 1.1.0 behaves differently from what you might expect, is logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

> **Where are the results?** This branch (`main`) holds the shared pipeline only. **Each person's experiments, configs and results are stored on their own branch** (for example `lisa-dtw`, `fardin-pca+hierarchical_pooling`, `jayden-instancespace`, `aprameya/componentwise-boosting`). Check out a branch to see that person's work. See [section 9](#9-branches-and-where-results-live).

---

## Contents
1. [What this is](#1-what-this-is)
2. [The flow](#2-the-flow)
3. [Quick start](#3-quick-start)
4. [Running an experiment](#4-running-an-experiment)
5. [Writing an experiment YAML](#5-writing-an-experiment-yaml)
6. [What the pipeline writes](#6-what-the-pipeline-writes)
7. [Adding your own selector](#7-adding-your-own-selector)
8. [Key design decisions and why](#8-key-design-decisions-and-why)
9. [Branches and where results live](#9-branches-and-where-results-live)
10. [Repository layout](#10-repository-layout)
11. [Feature list](#11-feature-list)
12. [Known limits](#12-known-limits)
13. [Glossary](#13-glossary)

---

## 1. What this is

We forecast one FRED-MD series (the **target**, e.g. INDPRO) with a neural network trained through BasicTS. Each of us has a different idea for **which other FRED-MD series should be used in training**: warping distance (DTW), PCA factors, boosting, instance spaces, correlation, and so on. This repo gives everyone the **same data, the same cleaning, the same training and the same scoring**. Each person writes only one small piece, a **selector**. Any difference in results then comes from the selector, not from someone's preprocessing.

## 2. The flow

```
 FRED-MD vintage ─► 1. Pick data ─► 2. Clean & transform ─► 3. SELECTOR (yours) ─► cutoff ─► 4. Build BasicTS dataset ─► 5. Train ─► 6. Evaluate ─► results table + report
                     (dates, target,   (train months only)    ranking, subset,       top-k if   (target = column 0)        (target-only   (target-only, vs
                      candidates)                             or derived series      ranking                                  early stop)    published data, AR)
```

Everything except box 3 is shared code.

## 3. Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/hu-lisa/curriculum-learning-econ-sem1
cd curriculum-learning-econ-sem1
pip install -e ".[dev]"          # fredpipe + pytest and ruff
pip install -e ".[fast]"         # optional: numba, makes DTW faster
pytest                           # install check + contract tests (under a minute)
python scripts/run.py configs/experiments/smoke_test.yaml   # ~2 min CPU sanity run
```

- Main dependencies (installed for you): `basicts==1.1.0` (pinned, because the pipeline relies on its exact behaviour), `torch`, `numpy`, `pandas>=2.0`, `pyyaml`, `pyarrow`, `scipy`, `matplotlib`, `scikit-learn`, `threadpoolctl`.
- The data vintage the committed configs use, `data/raw/fred-md-2026-11.csv`, is **already in the repo**. You only need to download anything if you want a different vintage (see [`data/raw/README.md`](data/raw/README.md)).
- Set `FREDPIPE_NO_NUMBA=1` to force the plain NumPy DTW code even when numba is installed.

## 4. Running an experiment

Every experiment is one YAML file in `configs/experiments/`. There are six scripts:

| Script | What it does | Trains? |
|---|---|---|
| `scripts/run.py <experiment.yaml>` | Runs the whole pipeline: data prep, selection, datasets, training, scoring | Yes |
| `scripts/report.py <experiment_name>` | Tables and plots for one experiment (error vs k, group mix) | No |
| `scripts/q1_group_alignment.py <experiment.yaml>` | DTW analysis: full pairwise DTW and correlation distance matrices, tested against the FRED-MD groups | No |
| `scripts/q2_cutoff_analysis.py <experiment_name>` | DTW analysis: where adding more series stops helping, with Diebold–Mariano tests | No |
| `scripts/dtw_view_comparison.py --v1 <name> --v1t <name>` | DTW analysis: puts two finished experiments side by side (DTW on levels vs transformed) | No |
| `scripts/inspect_ar_sharing.py <experiment.yaml> --out DIR [--k 5]` | AR-sharing diagnostics on training months: candidate scores, eligibility, and the top-k pools of `ar_sharing`, `ar_shared_slopes`, `correlation` and each `random_k` draw | No |

Note that `run.py`, `q1_group_alignment.py` and `inspect_ar_sharing.py` take the **YAML path**, while the others take the experiment's **`name`** (the `name:` field inside the YAML).

### `scripts/run.py` options

```bash
python scripts/run.py configs/experiments/my_exp.yaml --dry-run        # print the run list, train nothing
python scripts/run.py configs/experiments/my_exp.yaml --only-prepare   # stop after data prep and benchmarks
python scripts/run.py configs/experiments/my_exp.yaml                  # run everything
python scripts/run.py configs/experiments/my_exp.yaml --force          # re-run finished runs and recompute cached selections
python scripts/run.py configs/experiments/my_exp.yaml --outputs DIR    # write somewhere other than outputs/
python scripts/report.py my_exp
```

- **Always do a `--dry-run` first.** It prints how many runs a sweep will make, so you know the cost before training. It works even on a fresh clone without the vintage file.
- **Runs are resumable.** A run that already has `metrics.json` is skipped, so you can stop a sweep and start it again.
- **You rarely need `--force`.** If you edit your selector's own code, its cached selection and its run ids change automatically and only your runs are retrained. Use `--force` only after changing code *outside* your selector that it depends on.

### What happens, step by step

1. The YAML is merged over `configs/defaults.yaml` and expanded into a run list (every combination of the list-valued settings). Unknown keys are an error.
2. **Data prep, once per target.** Load the vintage, build the levels and transformed views, clean using training months only, split by date, and log any dropped series.
3. **Selection, once per selector, cached.** Each selector sees training months only and returns a ranking, a subset or derived series. Its output and a group report are saved.
4. **Cutoff (rankings only).** For each k, keep the top-k series. Subsets and derived series are used as they are. The target is always column 0.
   - k=0 (the target alone) runs **once per target** as `target_only` and is shared by every ranking selector.
   - If `random_k` is in the experiment, the planner also adds random-k runs **at the size of every subset and derived result**, so every method has a same-size random comparison.
5. **Dataset build.** Write the BasicTS `.npy` files.
6. **Training.** BasicTS trains with early stopping on the **target's** validation error, once per seed.
7. **Testing.** The model makes one-step-ahead forecasts through the test period, and the benchmarks (random walk, historical mean, AR) forecast the same months.
8. **Scoring.** Score the target only, against the **published** values, run the DM test against AR, and split recession vs expansion months. Each run adds one row to `outputs/results/results.parquet` as soon as it finishes.
9. **Report** (`scripts/report.py`). Tables and an error-vs-k plot go to `outputs/reports/<experiment>/`.

## 5. Writing an experiment YAML

Anything you leave out comes from [`configs/defaults.yaml`](configs/defaults.yaml), which documents every key. Settings marked "sweepable" there may be lists; each value becomes separate runs.

A minimal experiment:

```yaml
name: my_method_indpro                 # required; becomes outputs/runs/<name>/
data:
  targets: [INDPRO]
selection:
  selector: [my_method, random_k, correlation]   # always compare against baselines
  params:
    my_method: {alpha: 0.1}
  cutoff: {type: top_k, k: [0, 5, 10, 20, 40, 80, all]}   # used by ranking selectors only
seeds: [0, 1, 2, 3, 4]
```

The main settings, by section:

| Section | Key settings | Default |
|---|---|---|
| `data` | `vintage`, `targets` (sweepable), `candidates.rule` (`all` / `exclude_target_group` / `only_groups` / `list`), `start`, `end`, `train_end`, `val_end`, `split_ratios` (overrides the dates if set) | 2026-11 vintage, INDPRO, all candidates, 1960-01 to 2024-12, train to 2004-12, val to 2014-12 |
| `cleaning` | `outliers` (`iqr10` / `none`), `missing` (`ffill` / `drop_rows`), `max_missing_train`, `max_carry_months`, `drop_if_missing_after_train` | `iqr10`, `ffill`, 0.10, 12, false |
| `selection` | `selector` (sweepable), `params.<selector>`, `cutoff.type` (`top_k` / `score_threshold` / `module_default`), `cutoff.k` (sweepable), `cutoff.value` | see defaults file |
| `dataset` | `role` (`pooled` / `covariates`), `input_len` (sweepable), `horizons` (only `[1]` for now) | `pooled`, 12, `[1]` |
| `model` | `name` (sweepable: `auto`, `SmallMLP`, or any `basicts.models` class), `params` | `auto` = DLinear if pooled, TimeXer if covariates |
| `training` | `epochs`, `patience`, `batch_size`, `lr`, `weight_decay`, `loss` (`mae` / `mse`), `device` (`auto` / `cpu` / `cuda:0`), `stop_metric` (`mae` / `mse`) | 300, 30, 64, 0.001, 0.0005, `mae`, `auto`, `mae` |
| `evaluation` | `benchmarks`, `ar_order` (`bic` or an integer), `subperiods` (`nber` / `none`) | all three, `bic`, `nber` |
| top level | `seeds` (sweepable) | `[0, 1, 2, 3, 4]` |

Notes:
- **Relative paths resolve against the repo root**, so you can run from any folder.
- **Models.** `SmallMLP` is fredpipe's own small shared-weight MLP (defaults: 12 → 32 ReLU → 1; params `hidden_size`, `num_layers`, `activation` = relu / gelu / tanh, `dropout`). Any other name is looked up in `basicts.models`. For `TimeXer`, `patch_len` defaults to `min(16, input_len)`.
- **Run order** is target → selector → draw → k → model → input_len → seed.
- **Using a new vintage.** Add it to `data/raw/` named `fred-md-YYYY-MM.csv`, add a `!data/raw/fred-md-YYYY-MM.csv` line to `.gitignore`, and commit both with the YAML. `tests/test_data_files.py` fails if a committed config points at a missing or ignored vintage.

Built-in selectors and their parameters:

| Selector | Kind | Parameters |
|---|---|---|
| `target_only` | subset (empty) | none |
| `all` | subset (whole pool) | none |
| `same_group` | subset (target's FRED-MD group) | none |
| `random_k` | ranking (random order) | `n_draws` (each draw is its own set of runs) |
| `correlation` | ranking | `view`, `absolute` |
| `dtw` | ranking | `view`, `scaling`, `distance`, `fw_weights`, `fw_mode`, `nonpositive`, `window`, `normalize`, `lookback_years`, `save_paths_top_n` (all explained in `configs/defaults.yaml` and SPEC §3.4) |

Team members' selectors also on `main` (design notes in [`docs/experiments/`](docs/experiments/); parameters and defaults in each selector's `default_params`):

| Selector | Kind | What it does | Parameters |
|---|---|---|---|
| `ar_sharing` | ranking | Ranks candidates by how much partially pooling their AR slopes with the target's lowers the target's AR forecast MAE in held-out blocks of training months (levels view) | `lags`, `n_blocks`, `block_months`, `min_fit_rows`, `outliers`, `ridge_strength`, `pooling_strength` |
| `ar_shared_slopes` | ranking | As `ar_sharing`, but each pair shares one slope vector and keeps its own intercepts | as `ar_sharing`, without `pooling_strength` |
| `pca_lasso` | subset | PCA common-component ranking plus residual LASSO; picks `common_k` + `idiosyncratic_k` + `both_k` series, optionally capped by pairwise correlation | `n_factors`, `scoring_horizons`, `cv_splits`, `common_k`, `idiosyncratic_k`, `both_k`, `correlation_cap` |
| `scaled_pca_lasso` | subset | As `pca_lasso`, with each standardised candidate reweighted by its own training-only predictive slope (scaled PCA) | as `pca_lasso` |
| `random_capped` | ranking (random) | The same random order as `random_k` for each draw, filtered so no two kept series have absolute correlation above `correlation_cap` | `n_draws`, `correlation_cap` |

Committed example configs in `configs/experiments/`: `smoke_test.yaml` (tiny sanity run), `dtw_indpro_k_sweep.yaml`, `dtw_v1_q2_indpro.yaml` and `dtw_v1t_q2_indpro.yaml` (the DTW experiments, designs in `docs/experiments/`). Copy one as a starting point. `docs/experiments/` also holds the AR-sharing and PCA-LASSO design notes (`ar-sharing-indpro.md`, `pca-lasso-indpro.md`).

## 6. What the pipeline writes

Everything goes under `outputs/` (ignored by git, except `outputs/analysis/`). Full layout in SPEC §5.

```
outputs/
├── cache/selection/                          # cached selector outputs (reused across runs)
├── runs/<experiment>/
│   ├── experiment.yaml, run_list.csv         # the YAML as given, and the expanded run list
│   ├── prepared/<target>/                    # cleaned panels, dropped_series.csv, data_manifest.json
│   ├── selection/<target>/<selector>[-d<draw>]/
│   │   ├── selection.csv                     # your ranking or set, with groups
│   │   ├── diagnostics.json, group_report.csv
│   │   └── artifacts/                        # selector-specific files (e.g. DTW warping plots)
│   ├── benchmarks/<target>/                  # random walk, mean, AR forecasts and metrics
│   └── <run_id>/                             # one folder per training run
│       ├── config_resolved.yaml, selected_series.csv
│       ├── dataset/, basicts/                # BasicTS inputs, logs and checkpoints
│       ├── predictions.csv, metrics.json
│       └── run_info.json                     # git commit, timings, device, package versions
├── results/results.parquet                   # one row per run, across all experiments
├── analysis/<method>/...                     # outputs of the analysis scripts
└── reports/<experiment>/                     # summary_by_selector_k.csv, error_vs_k_<target>.png, group_mix_<target>.png
```

- Every run records the vintage's SHA-256 and the git commit, so any result can be traced to the exact data and code.
- A run's id includes a hash of its settings and of its selector's source code. Identical runs in two experiments get the same id.
- The report only uses the run ids in the experiment's current `run_list.csv`, so old and new results are never averaged together.

## 7. Adding your own selector

The full guide, with three complete worked examples, is [`docs/ADDING_A_SELECTOR.md`](docs/ADDING_A_SELECTOR.md). The short version:

1. Create `src/fredpipe/selection/<your_name>.py` (or a folder `src/fredpipe/selection/<your_name>/` with an `__init__.py` for a bigger method).
2. Subclass `BaseSelector`, add `@register_selector("<your_name>")`, set `output_kind` and `default_params`, and implement `select(inp) -> SelectionResult`. Nothing else to register: the package imports every module in `selection/` automatically.
   - `inp` holds **training months only**, in both views (`levels` and `transformed`), plus metadata and a seed.
   - Pick the output kind that fits your method:
     - **`ranking`**: series in order, best first (similarity, forward-selection order, importance). The pipeline sweeps k for you.
     - **`subset`**: a set where order means nothing (LASSO non-zeros, OCMT, a hand-picked list). Used as-is.
     - **`derived`**: new series you build (factors, averages). Name the new columns in `selected` and also implement `transform()`, which applies what you fitted on training data to every month.
   - `default_params` must list **every** parameter. A YAML parameter that is not listed is an error, which catches typos.
   - If `default_params` contains `n_draws`, the selector is treated as random and run once per draw.
   - If your method tunes itself (e.g. cross-validation), split the training months you were given. You never get val/test data.
3. Put extra outputs (plots, coefficients) in `diagnostics` or write them in `save_artifacts`.
4. Try it on its own first (guide §9), then add it to an experiment YAML under `selection.selector`, with parameters under `selection.params.<your_name>`.
5. Run `pytest` (or just `pytest tests/test_selector_contract.py -k <your_name>`). The contract tests pick up your selector automatically and check: valid output, no look-ahead leakage, same seed gives the same result, and (for derived) a causal `transform()`.

**Ground rules**
- **Only touch your own selector file(s).** Do not edit shared code in `data/`, `build/`, `train/` or `evaluate/` on your branch. If you need a change there, propose it to the team so everyone's results stay comparable.
- **Use only what `select()` is given.** Never read data files, the internet or other experiments' outputs inside a selector.
- **Keep `configs/defaults.yaml` as it is** unless the team agrees to change it. Put your settings in your experiment YAML.
- **Write down non-obvious choices** in `diagnostics` or a comment, so others can read your results without asking you.

**Tip for AI assistants working on this repo:** read `docs/SPEC.md` first, then `docs/DECISIONS.md`. The interfaces in SPEC §3.1–3.3 are a contract: extend them, but do not change existing fields.

## 8. Key design decisions and why

| Decision | Why |
|---|---|
| **Selectors return one of three output kinds: ranking, subset, or derived** | Not every method is a similarity measure. Rankings let the pipeline sweep k (and the order can later double as a curriculum order). Subsets and derived series plug in as they are. All three are compared against the same random-k baseline at the same size. |
| **Selectors see only the training period** | A selector that peeks at test months makes its forecasts look better than they really are (look-ahead leakage). The pipeline cuts the data before handing it over, and an automatic test checks this. |
| **The candidate pool is decided from training months only** | Series are dropped only for gaps in training months. Later gaps are forward-filled from the past (never backwards), and long carries are reported and warned about, never used to drop a series. |
| **Split by dates, pinned and committed FRED-MD vintage** | Ratios move whenever the date range changes, and FRED-MD values are revised every month. Fixed dates plus a fixed file mean everyone's test set is identical. |
| **Two views of the data: levels and transformed** | The model trains on the stationary, transformed version (FRED-MD tcodes). Some selectors (e.g. DTW, following Franses & Wiemann 2020) are defined on levels. |
| **Role of the extra series is a setting: `pooled` (default) or `covariates`** | *Pooled:* extra series are extra training examples for one shared model. *Covariates:* the model reads them as inputs to predict the target. In BasicTS the model choice quietly decides this, so we make it explicit. |
| **Scored on the target only, in real units, against published data** | BasicTS by default averages error over all series on the normalised scale, so runs with different numbers of series would score different things. Model inputs are cleaned, but forecasts are scored against the published (un-cleaned) values. |
| **Always compared with random-k and AR** | A method should beat **randomly chosen series of the same size**, and the simple AR model that is famously hard to beat on macro data. |
| **1-month-ahead forecasts, fixed split** | The simplest setting with the most test forecasts. Horizons and re-selection dates are kept as settings for later. |

## 9. Branches and where results live

- **`main`** holds the shared pipeline: data loading, cleaning, the selector contract, baselines, dataset build, training, evaluation, reports, tests and docs. It is the version everyone should build on.
- **Results are stored in individual branches.** Each team member works on their own branch, which holds their selector, their experiment YAMLs, their design notes and their results (for example under `outputs/analysis/<method>/`). Branches as of 2026-12-15:
  - `lisa-dtw`
  - `fardin-pca+hierarchical_pooling`
  - `jayden-instancespace`
  - `aprameya/componentwise-boosting`
- To look at someone's results: `git fetch origin` then `git checkout <branch>`.
- Changes to shared code go to `main` only after the team agrees, so that every branch's results stay comparable.

## 10. Repository layout

```
configs/
  defaults.yaml                 # every setting with its default and an explanation
  experiments/                  # one YAML per experiment
data/
  raw/                          # FRED-MD vintage CSVs (see data/raw/README.md)
  metadata/
    fredmd_series.csv           # mnemonic, description, group_id, group_name, tcode
    nber_recessions.csv         # NBER peak/trough months, for recession scores
    indicator_roles.csv         # Conference Board leading/coincident indicators mapped to FRED-MD
    FRED-MD Appendix/           # McCracken–Ng appendix the metadata is built from
docs/
  SPEC.md                       # interfaces and file formats (the contract)
  DECISIONS.md                  # decision log and BasicTS quirks
  ADDING_A_SELECTOR.md          # step-by-step guide with examples
  experiments/                  # experiment design notes
scripts/                        # run.py, report.py and the analysis scripts (section 4)
src/fredpipe/
  config.py                     # YAML loading, merging and validation
  pipeline.py, stages.py        # planning and running the sweep
  data/                         # load, clean, transform, split, panel
  selection/                    # selector contract, registry, cache, cutoff, baselines/, dtw/, ar_sharing/, pca_lasso/
  build/                        # BasicTS dataset and config build
  models/                       # fredpipe's own models (SmallMLP)
  train/                        # one training run
  evaluate/                     # metrics, benchmarks, DM test, results table
  report/                       # report tables and plots
  analysis/                     # analysis code behind the scripts
tests/                          # contract, leakage, BasicTS-behaviour and end-to-end tests
```

## 11. Feature list

**In** = built. **Later** = the design leaves room for it. IDs match `docs/SPEC.md`.

| Step | Built | Later |
|---|---|---|
| 1. Pick data | F1 pinned vintage with checksum · F2 series metadata (groups, tcodes) · F3 one or more targets · F4 candidate pool rule · F5 date range · F6 split by dates (ratios converted and saved) | |
| 2. Clean & transform | F7 tcodes + levels/log-levels view · F8 10-IQR outlier rule fitted on train · F9 forward-fill only, with carry reporting · F10 pool decided from training months · F11 row alignment after differencing | |
| 3. Selection | F12 one selector contract (ranking / subset / derived) · F13 plug-in registry · F14 shared cutoff · F15 baselines (target only, all, random-k, same group, correlation) · F16 selection cache · F17 group report · F19 automatic contract and leak tests | F18 cluster-vs-group report (ARI, NMI) |
| DTW selector | F20 data view · F21 scaling · F22 point distance (abs, squared, Franses–Wiemann) · F23 leak-free global feature · F24 guard for zero/negative values · F25 warping window · F26 cost normalisation · F27 lookback · F28 saved distances, lags and warping plots | F29 DTW clustering (cut for now) |
| 4. Dataset build | F30 BasicTS `.npy` files, target in column 0 · F31 val/test start `input_len` months early · F32 pooled / covariates role | |
| 5. Config & train | F33 one YAML per experiment, lists expand to a sweep · F34 dry run · F35 any BasicTS model (plus SmallMLP) · F36 loss matched to role · F37 early stopping on the target · F38 several seeds · F39 real units | F40 curriculum callback (add series in rank order) |
| 6. Evaluate | F41 target-only errors · F42 random walk, mean, AR(p) · F43 RMSE, MAE, MASE, RMSE relative to AR · F44 DM test vs AR (small-sample corrected) · F45 recession vs expansion scores · F46 run folders + shared results table · F47 error-vs-k report with random-k band | F48 re-select at several dates · F49 horizons 3/6/12 |

## 12. Known limits

- **Real-time data:** we use one final vintage, not the data as known at each date (Croushore & Stark 1999), so results are "pseudo out-of-sample".
- **Pooled role and lead/lag:** in `pooled` mode the model never sees another series' recent values when forecasting the target, so lead/lag information is not used, only "similar shape". `covariates` mode does use it.
- **One fixed split:** a single test window contains few recession months, so recession scores should always be read next to `n_recession`.
- **Horizon:** only 1-month-ahead forecasts (`horizons: [1]`) are supported for now.

## 13. Glossary

- **Target:** the series we forecast. **Candidates:** every other series a selector may pick.
- **Vintage:** one monthly release of the FRED-MD dataset. Values are revised between vintages.
- **tcode:** FRED-MD's code for making a series stationary (e.g. 5 = monthly change in log).
- **Leakage:** using information from the future (val or test period) while training or selecting.
- **DTW (dynamic time warping):** a distance between two series that allows one to be shifted or stretched in time before comparing.
- **Pooled / global model:** one model trained on many series at once, sharing its weights.
- **Covariates (exogenous inputs):** other series the model reads to predict the target.
- **Random-k band:** the range of errors when k series are chosen at random, over many draws.
- **DM test:** the Diebold–Mariano test of whether two forecasts' errors differ by more than chance.
