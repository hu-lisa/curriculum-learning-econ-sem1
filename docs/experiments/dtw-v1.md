# Phase 2: main experiment (v4: all sections decided, 2026-12-14)

2026-12-14. Everything below is a **lean for the first main experiment only**. Option lists for every parameter are in [parameter-catalog.md](parameter-catalog.md). Literature reasoning for the role and the model is in [a3-role-and-model.md](a3-role-and-model.md). Robustness checks and future experiments are in the **Parking lot** at the end, kept for later and not part of this run.

**Status key:** **Decided** = agreed with Lisa. **Lean** = my suggestion, not yet agreed.

---

## Part 1. The main experiment

### One-paragraph summary
- **Q1:** compute the warping distance between **every pair** of FRED-MD series on the training months, using one DTW setup modelled on Franses & Wiemann. Then test whether series are closer to their own FRED-MD group than chance, and catalogue the exceptions.
- **Q2:** for INDPRO, add training series in DTW order, $k = 0 \to$ all. Train a small pooled MLP at each $k$ with 10 seeds. Find where test error stops improving and starts rising, and check that DTW order beats random order at the same $k$.

### A. Scope
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| A1 | Q1 targets | **All series** (full pairwise distance matrix; DTW only, no training) | **Decided** (12-14) |
| A2 | Q2 targets | **INDPRO only** | **Decided** (12-14) |
| A3 | Role | **Pooled** | **Decided** (12-14) |
| A4 | Q1 data period | **Training months only** (same as Q2) | **Decided** (12-14) |
### B. Data and splits
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| B1 | Vintage | 2026-11 (committed) | **Decided** (12-14) |
| B2 | Panel start | 1960-01 | **Decided** (12-14) |
| B3–B5 | Splits | **Train 1960–1999, val 2000–2007, test 2008–2024.** The test window contains the 2008–09 and 2020 recessions (about 20 recession months vs 2 now) and 204 test months. | **Decided** (12-14) |
| B6 | Dates vs ratios | Dates | Decided (Phase 1) |
| B7 | Candidate pool | `all` | **Decided** (12-14) |
| B8 | Reference grouping (Q1) | FRED-MD 8 groups | **Decided** (12-14) |
### C. Cleaning
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| C1 | Outliers | `iqr10` (standard; inputs only; scoring uses published values; DTW uses uncleaned levels) | **Decided** (12-14) |
| C2 | Missing | `ffill` | **Decided** (12-14) |
| C3 | Max missing in train | 0.10 | **Decided** (12-14) |
| C4–C5 | Carry warning / post-train drop | 12 / false | **Decided** (12-14) |
### D. DTW (one setup, used for both Q1 and Q2)
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| D1 | View | `levels` (paper) | **Decided** (12-14) |
| D2 | Distance | `franses_wiemann` (paper's local + global features) | **Decided** (12-14) |
| D3 | Feature type | **`diff`**. The paper's `growth` mode can't handle the 8 spreads at all, and they can't be targets in the full matrix. `diff` keeps the paper's local/global structure and covers every series on one scale. | **Decided** (12-14) |
| D4 | Feature weights | local 1, global 1 (paper) | **Decided** (12-14) |
| D5 | Scaling | `znorm` (used by `diff`) | **Decided** (12-14) |
| D7 | Warping window | 12 months | **Decided** (12-14) |
| D8 | Normalisation | `n_plus_m` (paper) | **Decided** (12-14) |
| D9 | Lookback | whole training period | **Decided** (12-14) |
### E. Q1 analysis
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| E1 | Unit | full pairwise matrix | **Decided** (12-14) |
| E2 | Alignment statistics | (a) **own-group enrichment** among each series' 5, 10, 20 nearest, vs the random share; (b) **within- vs between-group distance ratio**; (c) **nearest-neighbour agreement** (is a series' closest series in its own group?) | **Decided** (12-14) |
| E3 | Significance | Permutation test: shuffle group labels 10,000 times | **Decided** (12-14) |
| E5 | Comparison measure | **Pearson correlation** on transformed data, the standard similarity, so we can say what DTW adds | **Decided** (12-14) |
| E6 | "Where it differs" | Group-by-group table of nearest neighbours; list of cross-group nearest pairs with their average lead/lag | **Decided** (12-14) |
| E7 | Explanation tests | (i) do trend type / tcode predict nearness better than group? (ii) are the cross-group matches known leading or coincident indicators? | **Decided** (12-14) |
### F. Q2 analysis
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| F1 | Cutoff type | `top_k` (number of series) | **Decided** (12-14) |
| F2 | $k$ grid | 0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 80, all | **Decided** (12-14) |
| F4 | "Detrimental" rule (fixed before looking) | **Cutoff** = the largest $k$ whose mean test RMSE is within one standard error of the best $k$ (the one-standard-error rule). **Detrimental from** = the smallest $k$ above the best whose RMSE is significantly worse than the best (DM test, 5%). Also report where DTW order stops beating the random-$k$ band. | **Decided** (12-14) |
| F5 | Selectors and controls | `dtw`; `random_k` (the order control); `correlation`; `same_group`; `target_only`; `all`. Reverse DTW moved to future steps. | **Decided** (12-14) |
| F6 | Random draws | 20 | **Decided** (12-14) |
| F7 | Ranking period | once, on training months | Decided (Phase 1, fixed split) |

### G. Model and training
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| G1 | Model | **SmallMLP**: 12 → 32 ReLU → 1, weights shared across series (must be built) | **Decided** (12-14) |
| G3 | Input length | 12 | **Decided** (12-14) |
| G4 | Horizon | 1 | Decided (Phase 1) |
| G5 | Epochs / patience | 300 / 30 | **Decided** (12-14) |
| G6 | Batch size | 64 | **Decided** (12-14) |
| G7 | Learning rate | 1e-3, fixed | **Decided** (12-14) |
| G8 | Weight decay | 5e-4 | **Decided** (12-14) |
| G9 | Loss | MSE (matches RMSE) | **Decided** (12-14) |
| G10 | Training effort across $k$ | early stopping on INDPRO validation; no step equalising | **Decided** (12-14) |
| G11 | Seeds | 10 | **Decided** (12-14) |### H. Evaluation
| # | Parameter | Main experiment | Status |
|---|---|---|---|
| H1 | Primary metric | Test RMSE (also relative to AR) | **Decided** (12-14) |
| H2–H3 | Benchmarks | random walk, mean, AR (BIC) | **Decided** (12-14) |
| H4 | Sub-periods | NBER recession / expansion, plus **COVID excluded** (2020-03 to 2021-06) | **Decided** (12-14) |
| H5 | Aggregation | mean ± sd over seeds (and draws) | **Decided** (12-14) |
| H6 | Tests | DM: DTW at each $k$ vs `target_only`; DTW vs random-$k$ at the same $k$; best $k$ vs other $k$ (for F4) | **Decided** (12-14) |
| H7 | Multiple comparisons | Only the pre-chosen tests above; report raw p-values with Holm-adjusted alongside | **Decided** (12-14) |
| H8 | Pre-registration | Freeze this file before the first test-set look | **Decided** (12-14) |### Build items this needs
1. `SmallMLP` model (custom BasicTS model; hidden size and layers exposed).
2. Q1 analysis script: pairwise matrix, statistics (a)–(c), permutation tests, tables.
3. Q2 analysis script: one-standard-error cutoff, DM comparisons, COVID-excluded scores.

### How the tests are computed (details for H5–H6)
- **Forecast per setting:** for each (selector, $k$, draw), average the 10 seeds' forecasts month by month. This seed-averaged forecast is what the DM tests use. RMSE mean ± sd are over the individual seeds.
- **Standard error for the one-SE rule:** sd of the 10 seeds' RMSE ÷ $\sqrt{10}$, at the best $k$.
- **DTW vs random-$k$ at the same $k$:**
  - DM test of DTW's seed-averaged forecast against the average of all 20 draws' seed-averaged forecasts.
  - Also report the share of the 20 draws whose RMSE is above DTW's.
- **Holm correction:** applied within each family: (1) DTW vs target-only across $k$; (2) DTW vs random across $k$; (3) best $k$ vs larger $k$.

### Rough cost
- **Q1:** about 122 targets × 2 s, so a few minutes. No training.
- **Q2 training runs:**

  | Selector | Runs |
  |---|---|
  | `dtw`, `correlation` | 13 values of $k$ × 10 seeds each, about 260 |
  | `random_k` | 20 draws × 13 values of $k$ × 10 seeds, about 2,600 |
  | Baselines | about 30 |
  | **Total** | **about 2,900** |

  At an estimated 5–15 s each (larger $k$ is slower), that's roughly 4–12 hours on CPU, which is an overnight run.

---

## Part 2. Parking lot (not in the main experiment)

### Robustness checks (same questions, different settings)
- **DTW setup:**
  - `fw_mode: growth` (paper-exact; spreads excluded)
  - `view: transformed` (cycles instead of trends)
  - `distance: abs` on z-normed data
  - window sweep 0 / 3 / 6 / 24 / none, where **window 0 = no warping** is the key "does warping matter" check
  - lookback 20 years
  - local-only vs global-only feature weights (also helps *explain* Q1)
- **Q1:**
  - full-sample version (descriptive, uses all months)
  - sub-period stability (pre/post 1984)
  - hierarchical clustering of the matrix with ARI vs groups (a picture only)
  - coarser grouping (real / nominal / financial)
  - window-0 DTW as a second comparison measure
- **Q2:**
  - more targets (PAYEMS, CPIAUCSL, UNRATE; one per group)
  - distance-threshold cutoff
  - 50–100 random draws
  - `exclude_target_group` pool
- **Model:**
  - capacity check at hidden size 8 and 128
  - DLinear (linear reference)
  - 1-layer LSTM
  - 2 hidden layers
  - fixed gradient steps across $k$
  - learning-rate grid
  - input length 6 / 24
- **Data:**
  - other vintages
  - start 1970 or 1985
  - `outliers: none`
  - old 2004/2014 split

### Future experiments (new questions)
- **Reverse DTW control** (add the farthest series first), as a stronger test that DTW order matters (moved out of the main experiment 12-14).
- **Covariates role** with a selector suited to it (lead-lag correlation, forward selection), with DTW's lag diagnostic as a candidate.
- **Re-selection at several forecast origins** (expanding window).
- **Longer horizons** (3 / 6 / 12 months).
- **Curriculum:** add series to training in DTW order over epochs (Koenecke & Gajewar style), using the ranking as the curriculum.
- **Teammates' selectors** compared against DTW on the same pipeline.
