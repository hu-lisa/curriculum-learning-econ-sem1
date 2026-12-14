# Decision log

One line per choice that `docs/SPEC.md` did not settle, and per place where BasicTS 1.1.0 behaved
differently from what SPEC.md says. Format: **what**: why. `README.md` is unchanged. `SPEC.md` (now
v1.2) describes the adopted changes below, and its old name for the team README (`TEAM_README`)
is fixed to `README.md`. Changes still proposed are listed at the end.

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
- **Levels are not outlier-cleaned.** They are only forward-filled (from earlier months), because the IQR rule is defined on stationary data.
- **Leading gaps in a series' training months (before its first value) are filled with the training median under `missing: ffill`.** Forward fill cannot reach them (e.g. `VIXCLSx` starts in 1962). With `drop_rows`, series with interior gaps in their training months are dropped and the leading months are trimmed instead; their val/test gaps are forward-filled as under `ffill`, because BasicTS cannot take NaN.
- **Cleaning order:** outliers → drop by train missing share → (opt-in `drop_if_missing_after_train`) → fill forward → report carried-forward runs. The target is never dropped; if it would be, the pipeline raises an error.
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
- **The `hash8` config hash excludes the experiment name and file paths, but includes the vintage and metadata SHA-256 and the selector's source hash.** Identical runs from two experiments get the same id, and moving the repo changes nothing.
- **Run order:** target → selector → draw → k → model → input_len → seed.
- **`--dry-run` works without the vintage file** (its SHA shows as `missing`), so a sweep can be planned on a fresh clone.
- **`--force` also recomputes cached selections**, and artifacts are rewritten whenever the selection changes. Since the cache key and run ids include the selector's source hash (below), `--force` is needed only after editing code outside the selector's own files. Test in `test_smoke_end_to_end.py`.
- **`horizons` must be `[1]`** (F49 is Later). Other values raise a clear error.

- **fredpipe's own models live in `fredpipe.models`** (a `MODELS` dict of name → `(Model, Config)`), looked up before `basicts.models`. This lets a custom model follow BasicTS's conventions without editing the installed package. `CHANNEL_INDEPENDENT` lists models whose weights are shared by construction; the `pooled` role accepts them. Their params are validated at config load by building the model once, so a bad `activation` fails before the sweep starts.
- **SmallMLP (DTW experiment, design G1):** `nn.Sequential` of `num_layers` × (Linear → activation → Dropout if > 0), then Linear to `output_len`, applied to every series with the same weights. `num_layers` must be ≥ 1, `activation` is one of relu | gelu | tanh, and `dropout` is in [0, 1). The defaults (32 / 1 / relu / 0.0) give 12 → 32 → 1, i.e. 449 parameters. `ROLE_DEFAULT_MODEL` is unchanged (DLinear for `auto`): the DTW experiment names SmallMLP explicitly. Tests: `tests/test_small_mlp.py` (shapes, 449 parameters, permutation equivariance, parameter count independent of `num_features`, a 3-epoch pipeline run).

**Selection**
- **The cutoff with `k` longer than a ranking** skips the run with a warning, as SPEC says. For `random_k` and full rankings, `k=all` equals the whole pool.
- **The selection cache pickles the fitted selector for `derived` kinds** next to the JSON. `transform()` needs the fitted state when a later run hits the cache.
- **`random_k.cache_key_params()` is `{}`.** Its only parameter, `n_draws`, decides how many draws there are, not what a given draw contains (the draw's seed is part of the key).
- **`correlation`: a pair with fewer than 12 overlapping months, or a constant series, scores 0** and is flagged in diagnostics, because scores must be finite.
- **`same_group` with an unknown target group (0)** returns an empty subset, with a note.
- **Group report:** per k, the count in each group, the share in the target's group, and the random expectation (the pool's share). For a `subset` it is a single row; for `derived` there is no report.

**DTW**
- **Each pair is compared on the months where both series have values** (flagged `common_span` when that is shorter than the window). Only `VIXCLSx` is affected on the 2026-11 vintage.
- **Skipped candidates (`nonpositive: skip`) are left out of `scores` and ranked last, alphabetically, with the reason in diagnostics.** The contract requires finite scores, so `+inf` is not used. SPEC v1.2 now says the same.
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

These were under "Proposed spec changes". They are now built and written into SPEC.md v1.2.

- **Forecasts are scored against the published data.** `y_true` for the models, the benchmarks' truth and the DM test all come from the raw transformed target `Panel.target_raw`: tcode applied, no outlier removal, no filling. Model inputs stay cleaned as before, and so do the benchmarks' inputs and AR fit, so models and benchmarks see the same information. INDPRO 2020-04 is now scored at −0.142, not −0.040. A test month with no published value is left out of every score, with a warning, and `n_test` counts the months actually scored. `metrics.json` records the truth used. Test: `test_planted_outlier_in_test_months_is_scored_at_its_raw_value`.
- **`n_recession` and `n_expansion` are in `metrics.json` and `results.parquet`** (two new columns after `rmse_expansion`). With test = 2015–2024 there are only 2 recession months (2020-03, 2020-04), so `rmse_recession` should be read with that count next to it.
- **k=0 runs once per target, as `target_only`, and is shared by every ranking selector.** The planner adds it whenever a ranking selector sweeps k=0 (and does not duplicate it if `target_only` is listed). Ranking selectors no longer run k=0 themselves. The report uses it as the first point of every ranking line and of the random-k band. In the full sweep this replaces 110 k=0 runs (dtw 5, correlation 5, random_k 100) with 5. Tests: `test_k0_runs_once_per_target_for_all_ranking_selectors`, smoke test.
- **The planner adds random-k runs at the size of every subset and derived result.** For a derived result the size is its number of new columns (e.g. 3 factors → random-k at k=3). This applies when `random_k` is in the experiment with a `top_k` cutoff. Sizes already in the sweep are not duplicated, and an empty subset uses the shared k=0. The runs use the same draws and seeds as the rest of `random_k`. To learn the sizes, planning, including `--dry-run`, builds each target's panel in memory and runs (or reads from the cache) the subset and derived selectors; this fills the selection cache. With no vintage, a dry run cannot know the sizes, so it warns and leaves those runs out. Tests: `test_random_k_also_runs_at_each_subset_and_derived_size`, kinds smoke test.
- **The selection cache key includes a hash of the selector's source files**: its module, or every `.py` file in its sub-package of `selection/` (e.g. all of `selection/dtw/`). Editing a selector therefore invalidates its cached selections. The hash is also written to `diagnostics.json`. Tests: `test_cache_key_changes_when_selector_code_changes`, `test_selector_source_files_cover_a_selector_package`.
- **The same source hash is part of every run's `hash8`.** Editing a selector gives its runs new ids, so they are re-run instead of reused, with no `--force`. Other selectors' runs keep their ids. Rows under the old ids stay in `results.parquet`, but the report uses only the run ids in the experiment's current `run_list.csv`, so old and new results are never averaged together. Test: `test_editing_a_selector_gives_its_runs_new_ids`.
- **The candidate pool is decided from training months only (`require_full_test` removed).** The only drop rules are `max_missing_train` and, under `drop_rows`, gaps inside training months; validation and test availability never removes a series. Later gaps are filled from the past only: both views are forward-filled across the train → val → test boundaries (never backwards), and leading training gaps keep the training-median fill. `target_raw` is never filled. Instead of dropping, `data_manifest.json` records, per series, the number of forward-filled val/test months and the longest carried-forward run (`val_test_carried_forward`, `series_over_max_carry`). A run longer than the new `cleaning.max_carry_months` (default 12) logs a warning but never drops. The old behaviour is an explicit opt-in, `cleaning.drop_if_missing_after_train: false`, which logs that it uses post-training information. The old key `require_full_test` fails with a message that points to the new name. On the 2026-11 vintage the INDPRO pool is unchanged (121 candidates). Tests: `test_val_test_missingness_never_changes_the_pool_or_training_values`, `test_gap_at_first_validation_month_takes_the_last_training_value`, `test_target_raw_is_never_filled`, `test_long_carry_is_reported_and_warned_but_never_dropped`, `test_old_rule_is_an_explicit_opt_in_that_warns`, `test_old_setting_name_fails_with_a_pointer_to_the_new_one`.

## DTW experiment v1 (docs/experiments/dtw-v1.md)

Choices made while building the DTW experiment. The design file itself is frozen (H8); none of these change it. The SmallMLP entries are under "Dataset, training, evaluation" above.

- **Files are named for the experiment.** The design is `docs/experiments/dtw-v1.md` (moved from the untracked main-experiment-v1.md, content byte-identical), and every markdown file written for this experiment has `dtw` in its name (`outputs/analysis/q1/<name>/dtw_q1_summary.md`, `outputs/analysis/q2/<name>/dtw_q2_summary.md`), so other teams' experiments can sit next to it. Shared docs (SPEC, DECISIONS, ADDING_A_SELECTOR) keep their names. The config and scripts keep the names they were requested under: `configs/experiments/main_v1_q2_indpro.yaml`, `scripts/q1_group_alignment.py`, `scripts/q2_cutoff_analysis.py`.
- **The design file is frozen by its SHA-256** in `tests/test_dtw_v1_config.py::test_design_file_is_frozen`. A changed design must be a new file (dtw-v2 and so on).
- **The Q2 config is checked against a hand-copied table of the design rows** (`test_config_matches_design`, one case per row ID). Settings the design does not name keep their defaults: `dtw.nonpositive: skip` (unused under `fw_mode: diff`), `dtw.save_paths_top_n: 5`, `training.device: auto`, SmallMLP `num_layers 1`, `activation relu`, `dropout 0`.
- **G10 "early stopping on INDPRO validation" uses the pipeline's existing rule**: the best epoch is the one with the lowest validation MAE on the target channel (`TARGET_METRIC`, checkpoint `*_best_val_MAE_target.pt`), while the training loss is MSE (G9). The design does not name the stopping metric, so this was not changed.
- **A subset as large as the whole pool maps onto random-k's k=all.** The `all` selector's size is the pool size (121 for INDPRO), so `stages.selection_sizes` reports it as `"all"`. With `all` in the swept k grid no extra random-k run is added; without it, random-k gets a k=all run noted as a subset/derived size. Before this, random-k would have run at k=121 as well as k=all, with the same columns. Test: `test_random_k_at_the_whole_pool_size_is_k_all_not_a_duplicate`.
- **Run count.** `scripts/run.py configs/experiments/main_v1_q2_indpro.yaml --dry-run` plans 2,890 runs: dtw 130, correlation 130 (13 k × 10 seeds, k=0 shared), random_k 2,600 (20 draws × 13 k × 10 seeds), and target_only, same_group and all at 10 each. The same_group size for INDPRO is in the k grid, so random-k adds no extra sizes. The design's cost table estimates about 2,900.

*Q1 (`scripts/q1_group_alignment.py`, `fredpipe.analysis.alignment`, `fredpipe.analysis.q1`)*
- **One panel, every series as target.** The panel is built once for the config's first target (INDPRO) and cut to training months by `make_selection_input`. Under `candidates.rule: all` the surviving series do not depend on the target, so it holds the same 122 series for any target. Each series is made the target by replacing the `SelectionInput`'s target and candidate list; the selectors run unchanged.
- **"DTW uses uncleaned levels" (C1)** is the panel's levels view: never outlier-cleaned, forward-filled from the past, with late starters' leading gaps kept. DTW compares those pairs over their common span (existing selector rule). This is the same input as the Q2 DTW ranking.
- **Symmetry.** DTW with a symmetric point cost, a symmetric band and `n_plus_m` is symmetric in exact arithmetic, so the check allows only 1e-12 + 1e-9·max|d|; above that the run stops with an error. The analysis uses the average of the two directions. On the 2026-11 vintage the largest DTW asymmetry is 0 and the largest correlation asymmetry 2.2e-16.
- **Correlation distance** = 1 − |ρ| from the `correlation` selector on the transformed view (cleaned, training months), the same numbers as the Q2 correlation ranking. A pair the selector flags (fewer than 12 common months or zero variance) gets |ρ| = 0, so distance 1.
- **Statistics.** Own-group enrichment (a) is the share of a series' k nearest that are in its own group, averaged over series (and over each group's series for the per-group rows); next to it are the permutation mean and the exact random share (n_g − 1)/(n − 1). Nearest-neighbour agreement (c) is the same share at k = 1, reported overall and per group. The within/between ratio (b) is the mean distance over unordered within-group pairs divided by the mean over between-group pairs. Neighbour ties keep vintage column order (stable sort).
- **Permutations.** Labels are shuffled over all series, so group sizes are kept, with `numpy.random.default_rng(seed)` (`--seed`, default 0); every matrix × labelling uses the same seed. p = (1 + #null ≥ observed)/(n_perm + 1) for the shares, and the same with ≤ for the ratio, where smaller means more aligned.
- **Trend types (E7 i)** come from the tcode, as specified: 1 levels; 2 and 5 first difference; 3 and 6 second difference; 4 and 7 other.
- **Cross-group pairs (E6)** have one row per series whose nearest neighbour is in another group, so a mutual pair appears twice, with `mutual` true. `dtw_avg_lag` is DTW's average signed lag of the neighbour against the series (positive = the neighbour leads). The correlation list shows DTW's lag too.
- **Indicator roles (E7 ii).** `data/metadata/indicator_roles.csv` maps the Conference Board LEI (8) and CEI (4) components to their closest FRED-MD series. Every source line says "approximate FRED-MD mapping", with the known gaps noted (ANDENOx includes aircraft; UMCSENTx is Michigan sentiment, not expectations; CLAIMSx is monthly). All 12 are in the 2026-11 vintage (`test_indicator_roles_match_the_committed_vintage`); a mnemonic missing from another vintage is a warning, not an error. Pairs are counted once (unordered) and compared with 1 − ((n − m)/n)((n − m − 1)/(n − 1)), the chance that a random pair of distinct series involves one of the m indicators kept by cleaning. This is reported per role and for both roles together.
- **Plots.** The heatmap orders series by group, then vintage order, and clips colours to the 2nd–98th percentile of off-diagonal distances (stated on the colour bar). The enrichment bars show one colour per k, with the permutation mean as a tick.
- **Output folder** defaults to `outputs/analysis/q1/<experiment name>` (`main_v1_q2_indpro`).

*Q2 (`scripts/q2_cutoff_analysis.py`, `fredpipe.analysis.cutoff`)*
- **k=0 of every curve is the shared `target_only` run.** Settings are ordered by `n_selected`, the row count of the run's `selected_series.csv`, so `all` sits at the pool size (121). The plot's x axis is symlog so k=0 shows.
- **Per-seed RMSE** is over published test months (`y_true` not NaN). sd uses ddof = 1, and se = sd/√n_seeds. RMSE relative to AR is mean RMSE / AR RMSE over the same months.
- **Random-k band:** each draw's mean RMSE over seeds, then the 10th and 90th percentile (numpy linear interpolation) and the mean across draws.
- **F4 details.** best_k ties go to the smaller k, and an undefined se counts as 0. cutoff_1se is the largest k in the grid, `all` included, whose mean is within one se of the best. detrimental_from uses family 3 (one-sided "greater": the larger k has the higher squared-error loss; Holm over the larger k) and is null if none is significant. dtw_stops_beating_random scans k ≥ 1 in size order.
- **DM families 1 and 2 are two-sided.** H6 gives no direction; the sign of the statistic shows it (negative = DTW has the lower loss). k = 0 is skipped in both because the forecasts are identical. Family 2's "share of draws above DTW" compares each draw's mean RMSE over seeds with DTW's mean RMSE over seeds.
- **DM tests run on `overall` (primary) and `covid_excluded` (secondary)**, with Holm within family × period; recession and expansion appear only in the RMSE tables. NaN p-values (fewer than 3 months or zero variance) are left out of Holm's m.
- **`dm_test` gained `alternative`** (`two-sided` default, `greater`, `less`); existing callers are unchanged. Test: `test_one_sided_dm_halves_the_two_sided_p`.
- **Runs without `predictions.csv` are listed, not fatal**: each setting reports its seed count. Folders of runs not in `run_list.csv` are never read.

## Proposed spec changes

- **A longer test window for recession claims.** Two recession months cannot support a claim either way.
