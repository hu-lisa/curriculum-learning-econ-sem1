# Decision log

One line per choice that `docs/SPEC.md` did not settle, and per place where BasicTS 1.1.0 behaved
differently from what SPEC.md says. Format: **what**: why. `SPEC.md` and `README.md` are unchanged.
Changes I would make to them are listed at the end.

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
- **Both YAMLs use `data/raw/fred-md-2026-11.csv`** (the vintage you supplied, moved from the repo root and renamed to the naming rule). SPEC's example names 2025-11.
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
- **`--force` also recomputes cached selections**, and artifacts are rewritten whenever the selection changes. The cache key does not include selector code, so an edited selector needs this. Test in `test_smoke_end_to_end.py`.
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
- **With `diff_fallback`, if either series of a pair has a value ≤ 0, both series use difference features** on their own z-normalised values, so the two feature vectors are comparable.
- **With `scaling: znorm` and `franses_wiemann`,** the growth features are computed on unscaled values and a warning is logged once per selection, as SPEC says.
- **On ties, backtracking prefers the diagonal step**, so self-distance paths are the identity and lags are 0.
- **`save_paths_top_n` is left out of the cache key.** It only controls how many plots are saved.
- **Speed:** INDPRO against 121 candidates over 540 training months takes about 1.8 s with window 12, including plots (2.6 s with NumPy only), and about 1 s with numba and no window. SPEC's target is under a minute. Set `FREDPIPE_NO_NUMBA=1` to force NumPy.

**Dataset, training, evaluation**
- **Derived columns may be NaN only in the first `input_len` months.** These are filled with 0 and a warning is logged, because BasicTS cannot take NaN.
- **Validation and test arrays start `input_len` months early** (SPEC §3.5). Every test month is predicted exactly once, which is checked against the panel's dates.
- **The AR benchmark is always computed** (`rel_rmse_ar` and the DM test need it), even if `evaluation.benchmarks` leaves it out.
- **The AR order is chosen by BIC on a common sample (t ≥ 12) for all p ≤ 12**, so the BIC values are comparable. The chosen order is then refitted on every training month it can use.
- **MASE scale:** the in-sample MAE of the one-step random walk on training months of the transformed target.
- **DM test:** two-sided p-value from Student's t with T−1 degrees of freedom (HLN). The result is NaN if the loss-difference variance is ≤ 0 or T < 3.
- **`results.parquet` gains one row as soon as each run finishes**, deduplicated on (experiment, run_id), keeping the last. A crash mid-sweep loses nothing, and a forced rerun replaces its row instead of adding one.
- **Orchestration lives in `pipeline.py` (planning and CLI) and `stages.py` (execution)**, which SPEC's layout does not name.

**Report**
- **The random-k band is the 10th–90th percentile across draws of each draw's mean RMSE over seeds**, with the mean line on top. Ranking selectors are lines with ±1 sd error bars. Subset and derived results are single points at their size. AR is a dashed line.
- **Group-mix bars:** one bar per ranking selector per swept k (k=0 left out) and one per subset, next to a "candidate pool (random expectation)" bar. A ranking at k equal to the whole pool is left out because it is the pool. `random_k` is represented by the pool bar. The palette was checked for colour-blind separation.
- **`summary_by_selector_k.csv`** holds the mean and sd over seeds and draws for every metric, plus `n_runs`, `n_seeds`, `n_draws` and a ready-made `rmse_mean_sd` text column.

**Tests**
- **Added `tests/test_basicts_contract.py`** for the BasicTS facts above, and the toy selectors in `tests/toy_selectors.py` (`toy_rank`, `toy_random`, the derived `example_pc1`). These are registered only while the tests run.

## Proposed spec changes

- **Outliers in the target's test months.** The IQR10 rule (fitted on train) also blanks extreme test values of the target, which are then forward-filled. On the 2026-11 vintage, INDPRO for 2020-04 (−0.142) becomes −0.040. The true values the models are scored on are therefore not the published data. Proposal: never clean the target's validation and test months, or score against the raw transformed target.
- **Very few test-period recession months.** With test = 2015–2024, the NBER recession sub-period is two months (2020-03, 2020-04), so `rmse_recession` is close to noise. Proposal: report `n_recession` next to it, or use a longer test window for recession claims.
- **Duplicate k=0 runs.** k=0 (target only) is identical for every ranking selector but runs once per selector. Proposal: run it once per target as the `target_only` baseline and reuse it.
- **Random-k at subset sizes.** SPEC says subset and derived results sit next to "the random-k band at the same size". Today random-k only runs at the swept k values. Proposal: the run planner adds random-k runs at each subset's size.
- **`+inf` for skipped DTW candidates conflicts with "scores are finite".** Proposal: say skipped candidates are left out of `scores` and ranked last (what is built).
- **`require_full_test` judges availability in validation and test months.** That is information from after `train_end` used to choose the pool. The effect is mild, but it is outside "cleaning statistics are fitted on training months". Proposal: decide the pool on training months, and fill or forecast through later gaps.
- **Selection cache key and code changes.** The key has no selector-code version, so an edited selector silently reuses stale cached results (only `--force` avoids this today). Proposal: add a hash of the selector's source file(s) to the key.
