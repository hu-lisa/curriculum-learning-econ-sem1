# fredpipe: a shared pipeline for testing "which series should we train with?"

**For:** VIP team members, and the AI assistants they use to extend this repo.
**Status:** design v1.1, 2026-12-13. Exact interfaces and file formats are in `docs/SPEC.md`. Feature IDs (F1–F49) are shared between the two files.

---

## 1. What this is, in one paragraph

We forecast one FRED-MD series (the **target**, e.g. INDPRO) with a neural network built in BasicTS. Each of us has a different idea for **which other FRED-MD series should be used in training**: warping distance (DTW), forward selection, LASSO, correlation, and so on. This repo gives everyone the **same data, the same cleaning, the same training and the same scoring**. Each person writes only one small piece, a **selector**. Any difference in results then comes from the selector, not from someone's preprocessing.

## 2. The flow

```
 FRED-MD vintage ─► 1. Pick data ─► 2. Clean & transform ─► 3. SELECTOR (yours) ─► cutoff ─► 4. Build BasicTS dataset ─► 5. Train ─► 6. Evaluate ─► results table + report
                     (dates, target,   (train-period only)    ranking, subset,       top-k if   (target = column 0)        (target-only   (target-only,
                      candidates)                             or derived series      ranking                                  early stop)    vs AR benchmark)
```

Everything except box 3 is shared code.

## 3. Key design decisions and why

| Decision | Why |
|---|---|
| **Selectors can return one of three output kinds: a ranking, a subset, or derived series** | Not every method is a similarity measure. **Ranking** (ordered list, e.g. DTW or forward selection's add-order): the cutoff becomes a shared setting, so the pipeline can sweep k for you, and the order can double as a **curriculum order** for later CL work. **Subset** (e.g. LASSO, OCMT, a hand-picked list): used as-is. **Derived** (new series such as factors): the module also supplies a transform fitted on training data. All three plug into the same pipeline and get compared against the same random-k baseline at the same size. |
| **Selectors see only the training period** | If a selector peeks at test months, its forecasts look better than they really are (look-ahead leakage). The pipeline cuts the data before handing it over, and an automatic test checks this. |
| **Split by dates, pinned FRED-MD vintage** | Ratios like 70/15/15 move whenever the date range changes, and FRED-MD values get revised every month. Dates plus a fixed file mean everyone's test set is identical. |
| **Two versions of the data: levels and transformed** | The model trains on the stationary, transformed version (FRED-MD tcodes). Some selectors (e.g. DTW, following Franses & Wiemann 2020) are defined on levels. |
| **Role of the extra series is a setting: `pooled` (default) or `covariates`** | "Using other series" can mean two different things. *Pooled:* they are extra training examples for one shared model (Montero-Manso & Hyndman; Déjà Vu). *Covariates:* the model reads them as inputs to predict the target (forward selection, LASSO). In BasicTS the model choice quietly decides this, so we make it explicit. |
| **Scored on the target only, in real units** | By default BasicTS averages error over *all* series and reports it on the normalised scale. Runs with different numbers of series would then be scoring different things. |
| **Always compared with random-k and AR** | "Better than using nothing" is not enough. A method should beat **randomly chosen series of the same size**, and the simple AR model that is famously hard to beat on macro data. |
| **1-month-ahead forecasts, fixed split** | Simplest setting, the most test forecasts, and it matches earlier coursework. The code keeps horizons and re-selection dates as settings for later. |

## 4. Feature list

**In** = built now. **Later** = the design leaves room for it.

### Step 1. Pick data
| ID | Feature | Why |
|---|---|---|
| F1 | Pinned FRED-MD vintage, with its checksum recorded in every run | Reproducibility; FRED-MD is revised monthly |
| F2 | Series metadata (description, FRED-MD group 1–8, tcode) | Lets every module and report use the official groups |
| F3 | One or more targets per experiment | A result on one target can be a fluke |
| F4 | Candidate pool rule (all / exclude target's group / some groups / list) | Lets us ask "does a method find useful series outside the obvious group?" |
| F5 | Date range, monthly frequency | — |
| F6 | Split by dates (ratios allowed, converted and saved) | Identical test sets across people |

### Step 2. Clean and transform
| ID | Feature | Why |
|---|---|---|
| F7 | Apply tcodes (transformed view) and keep a levels / log-levels view | Model needs stationary data; some selectors need levels |
| F8 | Outlier rule (more than 10 IQR from the median becomes missing), fitted on train only | Standard FRED-MD practice, made leak-free |
| F9 | Forward-fill missing values from earlier months only (never backwards, also across split boundaries), and report how long each val/test value is carried | Uses only the past |
| F10 | Decide the candidate pool from training months only: drop series with too many missing training months, and log why | Ragged series otherwise break training; later months must not choose the pool |
| F11 | Align rows after differencing | Second differences lose 2 months |

### Step 3. Selection
| ID | Feature | Why |
|---|---|---|
| F12 | One selector contract: same input; output is a `ranking`, a `subset`, or `derived` series | Anyone can swap modules, whatever kind of method they use |
| F13 | Plug-in registry: one file plus one decorator; no shared code edited | Keeps teammates from stepping on each other |
| F14 | Shared cutoff for rankings: top-k list or score threshold (subsets and derived outputs are used as-is) | Easy k sweeps; fair comparisons at equal size |
| F15 | Built-in baselines: target only, all, random-k, same group, correlation | The control groups every method must beat |
| F16 | Cache of selector outputs | DTW is slow-ish; sweeps reuse one computation |
| F17 | Group report for any ranking or subset: which FRED-MD groups the chosen series came from vs random | Shared tool for "do chosen series follow the official groups?" |
| F18 | Cluster-vs-FRED-MD-group report (ARI, NMI) | **Later.** For modules that cluster |
| F19 | Automatic tests every selector must pass (includes a leak test) | Catches the most common silent mistakes |

### DTW selector (Lisa's module)
Based on Franses & Wiemann (2020), "Intertemporal Similarity of Economic Time Series: An Application of Dynamic Time Warping," *Computational Economics* 56, 59–75.

| ID | Feature | Why |
|---|---|---|
| F20 | Data view: levels / log levels / transformed | The paper uses levels; we want to test the alternatives |
| F21 | Scaling: z-normalise or none | Standard in the DTW literature; the paper's features are already scale-free |
| F22 | Point distance: absolute, squared, or the paper's 4-feature distance (local growth rates + global relative deviations) | Lets us test whether the paper's distance matters |
| F23 | Paper's "global" feature computed within the training window only | It averages *all later points*, which would leak otherwise |
| F24 | Guard for series with zero or negative values (skip, or fall back to differences) | Growth rates break on rates and spreads |
| F25 | Warping window: the maximum lead/lag allowed | The paper has none; over decades of monthly data an unlimited shift is implausible |
| F26 | Cost normalisation: by N+M (paper) or path length | — |
| F27 | Lookback: whole training period or the last W years | Recent similarity may matter more |
| F28 | Saved distances, average lead/lag per series, warping plots for the top few | For checking and explaining results |
| F29 | DTW clustering (DBA K-means) | **Cut for now.** Focus is distance to the target |

### Step 4. Build the BasicTS dataset
| ID | Feature | Why |
|---|---|---|
| F30 | Write train/val/test `.npy` files with the target in column 0, plus `meta.json` | BasicTS's own format |
| F31 | Val and test files start `input_len` months early | Otherwise the first year of evaluation is silently lost |
| F32 | Role setting: pooled / covariates | See section 3 |

### Step 5. Config and train
| ID | Feature | Why |
|---|---|---|
| F33 | One YAML per experiment; lists expand into a sweep | Every setting in one saved place |
| F34 | Dry run that prints the run list | Know the cost before training |
| F35 | Any BasicTS model plus its parameters (default DLinear for pooled, TimeXer for covariates) | Freedom for researchers |
| F36 | Loss over all series (pooled) or the target only (covariates) | Matches the role |
| F37 | Early stopping on the **target's** validation error | Model choice must reflect the target |
| F38 | Several seeds per setting | Small-data neural nets vary a lot between seeds |
| F39 | Results in real units (`rescale=True`) | BasicTS default is off |
| F40 | Curriculum callback that adds series in rank order | **Later.** Ties back to the CL goal |

### Step 6. Evaluate and compare
| ID | Feature | Why |
|---|---|---|
| F41 | Target-only errors | Comparable across runs |
| F42 | Benchmarks: random walk, historical mean, AR(p) | Standard macro baselines |
| F43 | RMSE, MAE, MASE, RMSE relative to AR | — |
| F44 | Diebold–Mariano test vs AR (small-sample corrected) | Is a difference real or noise? |
| F45 | Recession vs expansion scores (NBER dates) | Similarity methods claim to help most in crises |
| F46 | One folder per run plus one shared results table | Anyone can trace and compare any result |
| F47 | Report: error vs k with a random-k band | The main picture for "how many series?" |
| F48 | Re-select at several forecast dates | **Later** |
| F49 | Horizons 3/6/12 | **Later** |

## 5. Running an experiment

```bash
pip install -e .
# put the FRED-MD vintage in data/raw/ (see data/raw/README.md)
pytest                                                    # install check + contract tests
python scripts/run.py configs/experiments/smoke_test.yaml  # ~2 min sanity run
python scripts/run.py configs/experiments/dtw_indpro_k_sweep.yaml --dry-run
python scripts/run.py configs/experiments/dtw_indpro_k_sweep.yaml
python scripts/report.py dtw_indpro_k_sweep
```

What happens, step by step:
1. The YAML is merged over `configs/defaults.yaml` and expanded into a run list.
2. **Data prep, once per target.** It loads the vintage, builds both views, cleans using training months only, splits by date, and logs any dropped series.
3. **Selection, once per selector, cached.** Each selector sees training months only and returns a ranking, a subset or derived series. Its output and a group report are saved.
4. **Cutoff (rankings only).** For each k, it keeps the top-k series. Subsets and derived series are used as they are. The target is always column 0.
5. **Dataset build.** It writes the BasicTS `.npy` files.
6. **Training.** BasicTS trains with early stopping on the target's validation error, once for each seed.
7. **Testing.** The model makes one-step-ahead forecasts through the test period, and the benchmarks forecast the same months.
8. **Scoring.** It scores the target only, runs the DM test against AR, and gives recession and expansion splits. Each run adds one row to `outputs/results/results.parquet`.
9. **Report.** It writes tables and an error-vs-k plot to `outputs/reports/<experiment>/`.

## 6. Adding your own selector (short version)

The full guide is in `docs/ADDING_A_SELECTOR.md`.

1. Create `src/fredpipe/selection/<your_name>.py`.
2. Subclass `BaseSelector`, add `@register_selector("<your_name>")`, and implement `select(inp) -> SelectionResult`.
   - `inp` holds training-month data only, in both views, plus metadata and a seed.
   - Pick the output kind that fits your method:
     - **`ranking`**: your method puts series in order (similarity, forward-selection order, importance). Return them best first in `selected`, with `scores` if you have them. The pipeline sweeps k for you.
     - **`subset`**: your method picks a set and the order means nothing (LASSO non-zeros, OCMT, a hand-picked list). Return the set in `selected`.
     - **`derived`**: your method builds new series (factors, averages). Name the new columns in `selected` and also implement `transform()`, which applies what you fitted on training data to every month.
   - If your method tunes itself (e.g. cross-validation), split the training months you were given. You never get val/test data.
3. Put any extra outputs (plots, coefficients) in `diagnostics` or write them in `save_artifacts`.
4. Add your parameters under `selection.params.<your_name>` in a YAML.
5. Run `pytest`. The contract tests pick up your selector automatically.

**Ground rules**
- Do not edit shared code in `data/`, `build/`, `train/` or `evaluate/` on your own branch. If you need a change there, propose it to the team so everyone's results stay comparable.
- Never read data files directly inside a selector. Use only what `select()` is given.
- Keep the same `configs/defaults.yaml` values unless the team agrees to change them.

**Tip for AI assistants working on this repo:** read `docs/SPEC.md` first. Interfaces in sections 3.1–3.3 are a contract: extend them, but do not change existing fields.

## 7. Known limits and open questions
- **Real-time data:** we use one final vintage, not the data as it was known at each date (Croushore & Stark 1999), so results are "pseudo out-of-sample".
- **Pooled role and lead/lag:** in `pooled` mode the model never sees another series' recent values when forecasting the target. Lead/lag information found by DTW is therefore not used, and only "similar shape" matters. `covariates` mode does use it.
- **One fixed split:** a single test period (e.g. 2015–2024) contains only one recession (2020).
- **Teammate modules:** these are not built yet; the contract may grow when they are added.

## 8. Glossary
- **Target:** the series we forecast. **Candidates:** every other series a selector may pick.
- **tcode:** FRED-MD's code for making a series stationary (e.g. 5 = monthly change in log).
- **Leakage:** using information from the future (val or test period) while training or selecting.
- **DTW (dynamic time warping):** a distance between two series that allows one to be shifted or stretched in time before comparing.
- **Pooled / global model:** one model trained on many series at once, sharing its weights.
- **Covariates (exogenous inputs):** other series the model reads to predict the target.
- **Random-k band:** the range of errors when k series are chosen at random, over many draws.
- **DM test:** the Diebold–Mariano test of whether two forecasts' errors differ by more than chance.
