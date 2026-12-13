# Decision log

One line per choice that `docs/SPEC.md` did not settle, and per place where BasicTS 1.1.0 behaved
differently from what SPEC.md says. Format: **what**: why. `README.md` is unchanged. `SPEC.md` was
changed only to fix one reference (it named the team README by an old name, `TEAM_README`; now `README.md`). Changes I would make to them
are listed at the end. Proposals that were adopted are under "Adopted spec changes".

## BasicTS 1.1.0: verified behaviour and deviations

Checked in the installed source (`basicts==1.1.0`, `easy-torch==1.3.3`, `torch` 2.12) and locked by
`tests/test_basicts_contract.py`. Each test fails if the behaviour changes.

- **Confirmed: metric tuples `("MAE_target", fn)` work.** The meter is named `val/MAE_target`, and `target_metric="MAE_target"` picks the best checkpoint `<Model>_best_val_MAE_target.pt`. Test: `test_metric_names_in_meter_and_best_checkpoint`.
- **Confirmed: `rescale=True` un-scales predictions and targets before metrics and before `save_results`.** The scaler is fitted on train rows only, and the loss stays on the normalised scale. Test: `test_rescale_gives_real_units`.
- **Confirmed: `EarlyStopping(patience)` reads `val/{target_metric}`** and stops training. Test: `test_early_stopping_watches_val_target_metric` (source check, plus a run with `lr=0` that stops at epoch 3 with patience 2).
- **Confirmed: `DLinearConfig.individual` defaults to `False`** (weights shared across channels). The build still asserts it for `pooled`.
- **Confirmed: checkpoints go to `ckpt_save_dir/<md5 of config>/`, not to `ckpt_save_dir` itself.** The code finds the `test_results/` folder by searching inside it.
- **Deviation: `test_results/*.npy` are raw `np.memmap` files with no `.npy` header**, so `np.load` fails on them. `read_test_results` reads them with the shapes recorded in `meta.json` and checks the byte size.
- **Deviation: `_save_results` computes each batch's offset as `batch_idx × current batch size`**, which puts the last, partial batch in the wrong rows. Workaround: `test_batch_size` equals the number of test windows, so the test set is one batch. A test reproduces the bug with batch size 10.
- **Deviation: BasicTS rebuilds the loss with `types.FunctionType(code, globals)`, which drops closures and default arguments**, and metric callables need a `__name__`. So the target loss and metrics are plain module-level functions that take `(prediction, targets, targets_mask)`, with no `functools.partial` and no closures.
- **Deviation: `test_interval` defaults to 1**, so BasicTS would run the test set every epoch. Set to `epochs + 1`, so the test set is evaluated only once, on the best checkpoint.
- **Deviation: easytorch caches loggers by name**, so every later run in the same process would write its log to the first run's file. `_reset_basicts_loggers` closes and forgets the `BasicTS-*` loggers before each run. Test: `test_each_run_gets_its_own_training_log`.
- **Deviation: `RMSE_target` in the BasicTS log is the mean of per-batch RMSEs** (only a metric named exactly `RMSE` gets the pooled RMSE meter). The RMSE reported in `metrics.json` and `results.parquet` is computed from the saved predictions, so it is exact.
- **Deviation: the runner resumes from any checkpoint it finds in `ckpt_save_dir`.** Each run therefore deletes its own run folder first (only reached when the run is not done, or under `--force`).
- **Deviation: `TimeXer` defaults to `patch_len=16`, which is longer than `input_len=12`, and then it fails.** When `model.params` does not set it, `patch_len` defaults to `min(16, input_len)`, and `patch_len ≤ input_len` is validated.
- **`best_epoch` is read from the `epoch` field of the best checkpoint** (`torch.load(..., weights_only=False)`). The file was written by the same run moments earlier, so it is trusted.
- **Timestamps layout is my choice:** `*_timestamps.npy` holds `[(month − 1)/12, (year − 2000)/100]` as float32. BasicTS only loads the array, and DLinear ignores it.

## Choices where SPEC.md was silent

**Data**
- **`data/metadata/fredmd_series.csv` comes from the McCracken–Ng updated appendix** (`data/metadata/FRED-MD Appendix/FRED-MD_updated_appendix.csv`, March 2024, SHA-256 `2c445e89…`, committed). The same appendix is used for every vintage: a series a future vintage adds gets group 0 with a warning, and the vintage's own tcodes win. Groups and tcodes were checked against it series by series: all 126 match, and the tcodes also match the 2026-11 vintage. Group sizes are 16/31/10/10/13/22/20/4. Descriptions are the appendix text verbatim (decoded from cp1252, whitespace collapsed), including its trailing colons. The appendix spells one mnemonic `IPB51222s`; the table uses the vintage's `IPB51222S`, because the loader matches vintage columns.
- **Both YAMLs use `data/raw/fred-md-2026-11.csv`, and it is committed** (public data, about 0.5 MB), so everyone runs on identical data. SPEC's example names 2025-11. `.gitignore` ignores `data/raw/*.csv` except the vintages that committed configs use. `tests/test_data_files.py` fails if a config points at a vintage that is missing or ignored.
- **`Panel.levels` holds raw levels. The log-levels view is built on demand** (`get_view(..., "log_levels")`), and positivity is judged on the frame passed in, i.e. the training months. This way one panel serves every view, and positivity in test months cannot decide a training transform.
- **Levels are not outlier-cleaned.** They are only forward-filled within each split, because the IQR rule is defined on stationary data.
- **Leading gaps in a series' training months (before its first value) are filled with the training median under `missing: ffill`.** Forward fill cannot reach them (e.g. `VIXCLSx` starts in 1962). With `drop_rows`, series with interior gaps are dropped and the leading months are trimmed instead.
- **Cleaning order:** outliers → drop by train missing share → fill → `require_full_test`. The target is never dropped; if it would be, the pipeline raises an error.
- **Candidate pool schema is `candidates: {rule, groups, series}`** (rules `all | exclude_target_group | only_groups | list`). SPEC's inline `only_groups: [..]` form does not fit one YAML mapping.
- **`split_ratios`, when set, overrides `train_end`/`val_end`.** The resulting dates are saved in the manifest.
- **Relative paths in YAML resolve against the repo root**, so runs behave the same from any working directory.
- **Recession months follow FRED's `USREC` convention: (peak, trough].** The peak month counts as expansion and the trough month as recession.

**Config and run identity**
- **`model.name: auto`** picks DLinear for `pooled` and TimeXer for `covariates`. Any `basicts.models` class name also works.
- **Added `training.weight_decay` (0.0005, the BasicTS default) and `training.loss` (`mae | mse`).** The loss is used by the `pooled` role; `covariates` always uses the target-column version.
- **Selectors declare `output_kind` and `default_params` as class attributes.** The run list needs the kind before any selector runs, and unknown YAML parameters fail loudly, like unknown keys.
- **A `default_params` entry `n_draws` marks a stochastic selector.** It gets one draw per selection seed `0…n_draws-1`, each with its own runs and folder (`<name>-d<draw>`).
- **k token in run ids:** `k<k>` for top-k, `kall` for all, `ksub` (subset), `kder` (derived), `kthr` (score threshold), `kmod` (module default). This keeps run ids short and makes the kind visible.
- **The `hash8` config hash excludes the experiment name and file paths, but includes the vintage and metadata SHA-256.** Identical runs from two experiments get the same id, and moving the repo changes nothing.
- **Run order:** target → selector → draw → k → model → input_len → seed.
- **`--dry-run` works without the vintage file** (its SHA shows as `missing`), so a sweep can be planned on a fresh clone.
- **`--force` also recomputes cached selections**, and artifacts are rewritten whenever the selection changes. Since the cache key includes the selector's source hash (below), `--force` is needed only after editing code outside the selector's own files. Test in `test_smoke_end_to_end.py`.
- **`horizons` must be `[1]`** (F49 is Later). Other values raise a clear error.

**Selection**
- **The cutoff with `k` longer than a ranking** skips the run with a warning, as SPEC says. For `random_k` and full rankings, `k=all` equals the whole pool.
- **The selection cache pickles the fitted selector for `derived` kinds** next to the JSON. `transform()` needs the fitted state when a later run hits the cache.
- **`random_k.cache_key_params()` is `{}`.** Its only parameter, `n_draws`, decides how many draws there are, not what a given draw contains (the draw's seed is part of the key).
- **`correlation`: a pair with fewer than 12 overlapping months, or a constant series, scores 0** and is flagged in diagnostics, because scores must be finite.
- **`same_group` with an unknown target group (0)** returns an empty subset, with a note.
- **Group report:** per k, the count in each group, the share in the target's group, and the random expectation (the pool's share). For a `subset` it is a single row; for `derived` there is no report.

**DTW**
- **Each pair is compared on the months where both series have values** (flagged `common_span` when that is shorter than the window). Only `VIXCLSx` is affected on the 2026-11 vintage.
- **Skipped candidates (`nonpositive: skip`) are left out of `scores` and ranked last, alphabetically, with the reason in diagnostics.** SPEC says `+inf`, but the contract requires finite scores. The ranking is the same either way.
- **One feature type per ranking: `fw_mode: growth | diff` (default `growth`).** The old `nonpositive: diff_fallback` gave growth features to all-positive pairs and difference features to pairs with a value ≤ 0. Those distances are on different scales (on synthetic data: similar positive pair about 0.07, unrelated positive pair about 0.39, fallback pair about 1.5), so spreads and rates sank in the ranking however similar they were.
  - `growth` is the paper's method. A candidate with a value ≤ 0 follows `nonpositive`, whose only value is now `skip` (ranked last, reason in diagnostics). A target with a value ≤ 0 is an error that tells the user to switch to `fw_mode: diff`.
  - `diff` uses differences and plain deviations on z-normalised values for every pair, whatever `scaling` says (as SPEC's `diff_fallback` did).
  - `nonpositive: diff_fallback` now raises an error that points to `fw_mode: diff`.
  - Each candidate's `feature_mode` is recorded in diagnostics and in `dtw_candidates.csv`, with totals in `feature_mode_counts`. Test: `test_one_feature_mode_per_ranking`.
- **Default `view` is `levels`** (in `defaults.yaml`, `dtw_indpro_k_sweep.yaml` and the class defaults). On `log_levels`, `fw_mode: growth` computes growth rates of logs, which is not the paper's method: a warning is logged and recorded in diagnostics. The other changed default, `nonpositive: skip`, follows from removing `diff_fallback`. No other default changed.
- **With `scaling: znorm` and `fw_mode: growth`,** the growth features are computed on unscaled values (they are already scale-free) and a warning is logged once per selection, as SPEC says. `scaling` then only affects the warping-path plots.
- **On ties, backtracking prefers the diagonal step**, so self-distance paths are the identity and lags are 0.
- **`save_paths_top_n` is left out of the cache key.** It only controls how many plots are saved.
- **Speed:** INDPRO against 121 candidates over 540 training months takes about 1.8 s with window 12, including plots (2.6 s with NumPy only), and about 1 s with numba and no window. SPEC's target is under a minute. Set `FREDPIPE_NO_NUMBA=1` to force NumPy.

**Dataset, training, evaluation**
- **Derived columns may be NaN only in the first `input_len` months.** These are filled with 0 and a warning is logged, because BasicTS cannot take NaN.
- **Validation and test arrays start `input_len` months early** (SPEC §3.5). Every test month is predicted exactly once, which is checked against the panel's dates.
- **The AR benchmark is always computed** (`rel_rmse_ar` and the DM test need it), even if `evaluation.benchmarks` leaves it out.
- **The AR order is chosen by BIC on a common sample (t ≥ 12) for all p ≤ 12**, so the BIC values are comparable. The chosen order is then refitted on every training month it can use.
- **MASE scale:** the in-sample MAE of the one-step random walk on training months of the cleaned transformed target. It is a training-side quantity, like the model inputs, so it is not changed by scoring against raw data.
- **DM test:** two-sided p-value from Student's t with T−1 degrees of freedom (HLN). The result is NaN if the loss-difference variance is ≤ 0 or T < 3.
- **`results.parquet` gains one row as soon as each run finishes**, deduplicated on (experiment, run_id), keeping the last. A crash mid-sweep loses nothing, and a forced rerun replaces its row instead of adding one.
- **Orchestration lives in `pipeline.py` (planning and CLI) and `stages.py` (execution)**, which SPEC's layout does not name.

**Report**
- **The random-k band is the 10th–90th percentile across draws of each draw's mean RMSE over seeds**, with the mean line on top. It covers the swept k and every subset size. Ranking selectors are lines with ±1 sd error bars. The shared k=0 run is the first point of every line and of the band. Subset and derived results are single points at their size. AR is a dashed line.
- **Group-mix bars:** one bar per ranking selector per swept k (k=0 left out) and one per subset, next to a "candidate pool (random expectation)" bar. A ranking at k equal to the whole pool is left out because it is the pool. `random_k` is represented by the pool bar. The palette was checked for colour-blind separation.
- **`summary_by_selector_k.csv`** holds the mean and sd over seeds and draws for every metric, plus `n_runs`, `n_seeds`, `n_draws`, `n_recession_test_months`, `n_expansion_test_months` and a ready-made `rmse_mean_sd` text column.

**Tests**
- **Added `tests/test_basicts_contract.py`** for the BasicTS facts above, and the toy selectors in `tests/toy_selectors.py` (`toy_rank`, `toy_random`, the derived `example_pc1`). These are registered only while the tests run.
- **Added `tests/test_scoring_truth.py`** (a planted outlier is scored at its raw value) and **`tests/test_data_files.py`** (config vintages are present and not ignored; every `*.md` named in the docs exists).

## Adopted spec changes (2026-12-13)

These were under "Proposed spec changes" and are now built.

- **Forecasts are scored against the published data.** `y_true` for the models, the benchmarks' truth and the DM test all come from the raw transformed target `Panel.target_raw`: tcode applied, no outlier removal, no filling. Model inputs stay cleaned as before, and so do the benchmarks' inputs and AR fit, so models and benchmarks see the same information. INDPRO 2020-04 is now scored at −0.142, not −0.040. A test month with no published value is left out of every score, with a warning, and `n_test` counts the months actually scored. `metrics.json` records the truth used. Test: `test_planted_outlier_in_test_months_is_scored_at_its_raw_value`.
- **`n_recession` and `n_expansion` are in `metrics.json` and `results.parquet`** (two new columns after `rmse_expansion`). With test = 2015–2024 there are only 2 recession months (2020-03, 2020-04), so `rmse_recession` should be read with that count next to it.
- **k=0 runs once per target, as `target_only`, and is shared by every ranking selector.** The planner adds it whenever a ranking selector sweeps k=0 (and does not duplicate it if `target_only` is listed). Ranking selectors no longer run k=0 themselves. The report uses it as the first point of every ranking line and of the random-k band. In the full sweep this replaces 110 k=0 runs (dtw 5, correlation 5, random_k 100) with 5. Tests: `test_k0_runs_once_per_target_for_all_ranking_selectors`, smoke test.
- **The planner adds random-k runs at each subset's size.** This applies when `random_k` is in the experiment with a `top_k` cutoff. Sizes already in the sweep are not duplicated, and an empty subset uses the shared k=0. The runs use the same draws and seeds as the rest of `random_k`. To learn the sizes, planning, including `--dry-run`, builds each target's panel in memory and runs (or reads from the cache) the subset selectors; this fills the selection cache. With no vintage, a dry run cannot know the sizes, so it warns and leaves those runs out. Derived results get no extra sizes (not requested). Tests: `test_random_k_also_runs_at_each_subset_size`, kinds smoke test.
- **The selection cache key includes a hash of the selector's source files**: its module, or every `.py` file in its sub-package of `selection/` (e.g. all of `selection/dtw/`). Editing a selector therefore invalidates its cached selections. The hash is also written to `diagnostics.json`. Tests: `test_cache_key_changes_when_selector_code_changes`, `test_selector_source_files_cover_a_selector_package`.

## Proposed spec changes

- **Write the adopted changes into SPEC.md.** SPEC still describes the old behaviour in four places:
  - `nonpositive: diff_fallback` and `view: log_levels` in §2.3 and §3.4 (now `fw_mode`, `view: levels`, `nonpositive: skip`);
  - the results columns in §5 (now with `n_recession`, `n_expansion`);
  - `Panel` in §3.1 (now with `target_raw`);
  - the run list in §3.2 and §4 (shared k=0, random-k at subset sizes, the source hash in the cache key).
- **A longer test window for recession claims.** Two recession months cannot support a claim either way.
- **Random-k at derived sizes.** SPEC §3.2 also promises an equal-size random-k band for derived results. Only subset sizes are added today.
- **`+inf` for skipped DTW candidates conflicts with "scores are finite".** Proposal: say skipped candidates are left out of `scores` and ranked last (what is built).
- **`require_full_test` judges availability in validation and test months.** That is information from after `train_end` used to choose the pool. The effect is mild, but it is outside "cleaning statistics are fitted on training months". Proposal: decide the pool on training months, and fill or forecast through later gaps.
- **Run ids and selector code.** An edited selector's selection is now recomputed, but its finished runs keep their run ids, so they are skipped and keep their old results unless `--force` is passed. Proposal: include the selector's source hash in `hash8`, so editing a selector automatically gives new runs.
