# INDPRO instance-space pilot

This pilot adds two ways to pick which economic series to include when training a model to
forecast U.S. industrial production (INDPRO) one month ahead. The experiment asks whether training with
series that **behave like INDPRO** helps more than training with series that **behave differently
from one another**. Both methods plug into the team's existing `fredpipe` pipeline.

**Status.** All 120 forecasting fits completed. INDPRO-only had the lowest mean test RMSE
among the neural configurations. Nearest slightly lowered MAE relative to INDPRO-only, while
coverage raised both errors.

## Forecast results

All fits scored the same 120 months, January 2015 through December 2024, in INDPRO
log-difference units. Lower is better. The random row averages 20 memberships, with five
training seeds per membership.

| Training data | Fits | Mean test RMSE | Mean test MAE | RMSE change vs. INDPRO-only |
|---|---:|---:|---:|---:|
| INDPRO only | 5 | 0.016514 | 0.007954 | — |
| INDPRO + nearest five | 5 | 0.016779 | 0.007864 | +1.6% |
| INDPRO + coverage five | 5 | 0.017639 | 0.008618 | +6.8% |
| INDPRO + correlation five | 5 | 0.016770 | 0.007875 | +1.5% |
| INDPRO + random five | 100 | 0.016963 | 0.007753 | +2.7% |

Both instance-space selectors had higher RMSE than INDPRO-only in all five matched seeds.
Nearest and correlation were close on RMSE. Nearest beat 12 of 20 seed-averaged random
memberships, while coverage beat 1 of 20. Two random memberships beat INDPRO-only.
The shared autoregressive (AR) benchmark scored 0.016474 RMSE and 0.007878 MAE.

Nearest's MAE was 1.1% lower than INDPRO-only. RMSE gives larger misses more weight,
and the two recession months accounted for about 60% of INDPRO-only squared error.
That makes the metric choice consequential on this split and leaves little evidence about
performance across recessions. The random reference band (0.016585–0.017402 RMSE)
shows the 10th–90th percentiles across seed-averaged random memberships.

## How the method works

1. **Use the same training months for every series.** Start with the team's cleaned and
   transformed data. Find the longest uninterrupted stretch of training months with usable
   values for INDPRO and every eligible series. For this pilot that was January 1960 through
   December 2004.
2. **Describe how each series behaves.** Measure how concentrated its fluctuations are at
   different frequencies, how strong its trend and yearly seasonal pattern are, and how closely
   its values relate to those one month and one year earlier.
3. **Put each series on a map.** Standardize the five measurements so each starts on a
   comparable scale. Use principal component analysis (PCA) to turn the five measurements
   into two coordinates. The two axes captured 92% of feature variation in this pilot.
4. **Pick five series using each rule.**

| Selector | How it picks series |
|---|---|
| `instance_near` | Take the five closest to INDPRO on the map. |
| `instance_coverage` | Start with INDPRO. At each step, add the series whose closest point in the current set is farthest away. This spreads the five selections across the map. |

Compare both selections with INDPRO alone, the five series with the strongest absolute
correlation to INDPRO, and 20 random groups of five. Each group uses the same five model
training seeds. The extra series help train a shared model. At forecast time the model uses
INDPRO's own history.

## What makes the selection reproducible

- **Training-only calculations.** The pipeline cuts off the data before feature extraction,
  scaling, PCA, and ranking. Replacing later rows in tests yielded identical rankings.
  The shared candidate filter checks later data availability. Turning it off for this pilot
  produced the same candidate list and training data.
- **Deterministic rankings.** Both selectors use the same map, break exact distance ties
  alphabetically by series ID, and return complete rankings. The runner takes the requested
  number of series from the top of each ranking.
- **Visible failure cases.** The selector reports an error if the common training span is
  shorter than 120 months, an input series has zero variance, or there are too few independent
  features to build the map. Feature flags and the PCA audit make numerical issues traceable.
- **Reviewable outputs.** The preflight saves the feature table, map, complete rankings,
  baseline memberships, and resolved configuration. Tests cover the selector contract,
  repeatability, cache restore, and the shared dataset builder.

For the exact estimators, see [Frozen selection recipe](#frozen-selection-recipe). For the
selected series and verification results, see [What the preflight found](#what-the-preflight-found)
and [Reproduce and verify](#reproduce-and-verify). Follow-up ideas are in
[Next steps and open questions](#next-steps-and-open-questions).

## Frozen selection recipe

Use the team's cleaned transformed training view, with INDPRO and all eligible candidates.
Find the longest consecutive monthly block finite across those series, breaking ties in favor of
the earliest start and requiring at least 120 months. Standardize each series using its block mean
and population standard deviation. The feature table has one row per series.

| Feature | Estimator | Observed minimum–maximum |
|---|---|---:|
| Spectral entropy | Welch spectrum with Hann window, monthly sampling, segment length min(128, N), half overlap, FFT 256, constant detrending, one-sided mean density. Drop DC, normalize powers, then compute entropy divided by log(number of retained bins). | 0.494–0.987 |
| Trend strength | Clip 1 − var(remainder) / var(signal − seasonal) to [0, 1]. | 0.000–0.961 |
| Seasonal strength | Clip 1 − var(remainder) / var(signal − trend) to [0, 1]. | 0.040–0.762 |
| ACF1 | Signed centered autocovariance numerator at lag 1 divided by the total centered sum of squares, before STL. | −0.646–0.972 |
| ACF12 | Same estimator at lag 12. | −0.216–0.731 |

STL uses period 12, seasonal 13, trend 25, low-pass 13, all degrees and jumps 1,
robust=False, and 5 inner and 0 outer iterations. Both strengths use population variances and
flag a denominator at most 1e−12 as zero strength. Constant series and invalid geometry raise an
error. Across series, population-standardize each feature and report columns whose standard
deviation is at most 1e−12. Require two independent dimensions. Fit one unwhitened two-component PCA
using full SVD. The map includes INDPRO. The two rankings share this map and break exact distance
ties by mnemonic. The nearest rule sorts by distance to INDPRO. Coverage repeatedly picks the
candidate farthest from its closest member of the set anchored at INDPRO. The shared runner
takes the top five. Full standardized-feature distances are an audit only.

The method adapts the feature-space idea from Kang, Hyndman and Smith-Miles (2017).
Monthly periodicity is fixed, the cleaned transformed inputs can be nonpositive, and this
pilot uses annual-lag ACF in addition to lag-one ACF. [Paper](https://robjhyndman.com/publications/ts-feature-space/)

## What the preflight found

The common block covers 540 months from 1960-01 through 2004-12 and contains INDPRO and
121 eligible candidates. Four candidates exceeded the training missingness threshold.
The audit reran shared panel construction with later availability filtering disabled and found
identical ordered candidates and training values. The configured pilot retains the shared filter.
All five feature columns were retained, and no small-denominator flags were recorded.
The two selectors' feature and coordinate tables matched byte for byte across independent preflight
processes. Shared contract tests scrambled later rows and verified identical ranking outputs.

| Approach | Ordered top five | Official FRED-MD groups |
|---|---|---|
| Nearest | IPMAT, HWIURATIO, IPBUSEQ, IPMANSICS, IPDMAT | 4 Output and income, 1 Labor market |
| Coverage | BOGMBASE, PERMITS, INVEST, COMPAPFFx, TOTRESNS | 3 Money and credit, 1 Housing, 1 Interest and exchange rates |
| Correlation | IPMANSICS, CUMFNS, IPFPNSS, IPMAT, IPFINAL | 5 Output and income |

PC1 and PC2 retain 68.11% and 23.88% of feature variance (91.99% total), with eigenvalues
3.4336 and 1.2038. PC1 loads positively on trend and both ACFs and negatively on entropy.
PC2 loads most strongly on seasonal strength. Three 2D neighbors also appear in the five
nearest in full feature space (IPBUSEQ, IPMANSICS, IPMAT). The two instance-space sets
share zero members. Correlation shares IPMAT and IPMANSICS with nearest and zero with coverage.
The coverage radius in the PCA map is 1.817 versus 8.137 for nearest, including the target in
both sets. The 20 random top-five memberships are distinct, each overlaps either instance set
in at most one series, and the complete overlaps and group counts are saved.

## Reproduce and verify

Upstream base `742679c4f8fcb0e31ac52c32abafb00a134f7ce7`.
Executed code revision `76d490413ce4a19e108da4acb545de5683583211`. The commit records the
exact source used for preflight, smoke, and dry run. The working copy was reconstructed as a
shallow checkout after verifying the upstream ZIP tree and signed commit object against GitHub.
The handoff patch was checked before application and all work was restricted to additive pilot
files. The preflight now uses the shared planner's run specs, selection and dataset cutoff
functions to save the actual seed, kind, and membership for every draw. Integration tests
exercise cache restore, artifacts, and the shared train-array builder. The maps include a zoom
around INDPRO. The statistical estimators, PCA geometry, and comparison design follow the handoff.

Use the repository's editable install with BasicTS 1.1.0 and install
`configs/experiments/instance_space_requirements.txt` alongside it. In this environment, Git and
pip could not resolve external hosts from the terminal. Verification used a private copy of the
existing Python 3.11.7 environment, official PyPI wheels and cached wheels, followed by
`pip install --no-index --no-build-isolation --no-deps -e .`. Setuptools 82.0.1 built the editable
package, then BasicTS's runtime pin 59.5.0 was restored, resolving the reported dependency
conflict. BasicTS, Torch and the shared numerical dependencies kept their installed versions.
The private copy used scikit-learn 1.8.0 (the draft's tested version), statsmodels 0.14.6,
PyArrow 25.0.1, Torch 2.5.1, NumPy 1.26.4, pandas 2.2.3, SciPy 1.17.1 and matplotlib 3.9.4.
The complete package freeze is in `outputs/verification/environment-freeze.txt`.

| Command in the verified environment | Observed result |
|---|---|
| `python -m pip check` | Exit 0, no broken requirements after restoring the runtime pin |
| `python scripts/prepare_instance_space.py` | Exit 0, 4.75 s wall time on the final code |
| `python -m pytest` | Exit 1, 184 passed, 1 failed, 1 skipped. Shared optional numba test skipped because numba is absent. |
| `python -m pytest -q tests/test_instance_space_features_geometry.py tests/test_instance_space_selectors.py tests/test_selector_contract.py -k instance` | Exit 0, 13 passed |
| `python scripts/run.py configs/experiments/smoke_test.yaml` | Exit 0, 5 shared fits completed, 5.43 s wall time |
| `python scripts/run.py configs/experiments/instance_space_indpro_pilot.yaml --dry-run` | Exit 0, 120 run IDs matched the preflight list in order, 1.67 s wall time |

The shared DTW log-capture test failed because the warning goes to stderr while the shared
logger has propagation disabled, so `caplog.text` is empty. The same failure reproduced on an
untouched archive of the upstream base using
`python -m pytest -q tests/test_basicts_contract.py tests/test_dtw.py`
(62 passed, 1 failed, 1 skipped). The shared synthetic smoke tests passed in the full suite.
Both the pytest output and the real-vintage smoke output are retained under `outputs/verification/`.
Smoke training was used for functionality and timing; its forecast errors did not inform the
experiment design.

The two input SHA-256 checksums are:

| File | SHA-256 |
|---|---|
| `data/raw/fred-md-2026-11.csv` | `78456359a2be3cf62ccfeb3a9283063fd0865c415a4d8f1b71ab7d70d617f947` |
| `data/metadata/fredmd_series.csv` | `3c5db7ca8edd19a8e70081cbc5ffe41864a99c39d334befaf5f252f9562c3e09` |

Artifacts are under `outputs/preflight/instance_space_indpro_pilot/`. The preflight directory
contains `run_list.csv`, `resolved_runs.json` keyed by run ID, `memberships.json`,
`selected_overlaps.json`, `group_composition.json`, `provenance.json`, and
`prepared/INDPRO/` (manifest, panels, and dropped-series report). Each selection folder
contains its complete ranking or the empty control in `result.json`. Each instance selector's
`artifacts/` contains feature values, scaling, PCA loadings and variance, coordinates,
pairwise distances, membership ranks, and six maps. Review the shared preparation manifest for
the final eligibility and calendar. The script requires a clean branch and a fresh output
directory, so archive an existing preflight directory before regenerating it.

## Execution and cost

The run completed 5 target-only, 5 nearest, 5 coverage, 5 correlation, and 100 random-k
fits, for 120 unique fits. Each membership used training seeds 0–4. Random selection
used draw IDs as selection seeds 0–19. The shared target-only control uses no selection cutoff.
All other fits use k=5. The inherited task is pooled DLinear with shared weights, 12 input months,
one-month horizon, Adam (learning rate 0.001, weight decay 0.0005), batch size 64, MAE loss, and
best target validation MAE checkpointing (300 epochs maximum, patience 30).
The split ends in 2004-12, 2014-12, and 2024-12. The 36,000 summed fit-epoch cap includes
30,000 random-k fit-epochs. Epochs and optimizer updates actually used will depend on each fit.

The full run took 161.14 seconds on an Apple M4 MacBook Air (CPU, 10 cores, 24 GB RAM).
The report took 0.81 seconds. The fits used 11,377 of the maximum 36,000 epochs. Chosen
checkpoints ranged from epoch 19 to 166. The scientific run used the source tree published
at `dc1864a6cee9f8400be6bfe78972e0eccb6083b0`. Its local Git revision was
`2240d2489386bf267a2d0591ba37bb7574243e71`, which differs from the preflight revision
only in documentation. The data checksums, package versions, and selector hashes matched
preflight. An audit verified every frozen configuration and membership, checked that all fits
shared the same test dates and observations, and recomputed RMSE and MAE from the forecasts.

```bash
python scripts/run.py configs/experiments/instance_space_indpro_pilot.yaml
python scripts/report.py instance_space_indpro_pilot
```

Both commands exited 0. The shared report, RMSE chart, and per-seed and per-random-draw
comparisons are in `outputs/reports/instance_space_indpro_pilot/`. Saved forecasts, metrics,
and memberships are in `outputs/runs/instance_space_indpro_pilot/`. The execution and audit
logs are in `outputs/verification/pilot-execution/`. The summary also records MASE, RMSE
relative to AR, the DM comparison against AR, and recession and expansion errors.

## Next steps and open questions

1. **Check whether the result holds across time.** Predeclare additional forecast windows
   and keep the model, one-month horizon, and k=5 fixed. Refit the feature map from the
   training data available at each cutoff. Compare against INDPRO-only, correlation, and AR.
   How much do the rankings and forecast errors change with the window?
2. **Check whether the two-dimensional map matters.** Three of the five nearest series
   were the same in the full five-feature space. On the additional windows, compare the
   two nearest rules with the feature definitions and model fixed. Does discarding the
   remaining feature variation change the forecast result?
3. **Test diversity among plausible matches.** Coverage chose distant series and raised
   both test errors here. A follow-up could first shortlist series similar to INDPRO, then
   pick a diverse five within that shortlist. Does this give the model useful variety while
   avoiding the most distant series?
4. **Test training order separately.** Once a membership rule is worth carrying forward,
   hold its selected series fixed and compare a predefined training order with ordinary
   pooled training under the same budget. That isolates the curriculum question.

This pilot uses one target, model, split, and revised FRED-MD vintage. Prior inspection of
the test split outside the pilot is unknown. For follow-up comparisons, agree on the
selection rule and primary metric before reviewing the new test errors. A different value
of k or a new forecast target can be a separate test after the time-window check.
