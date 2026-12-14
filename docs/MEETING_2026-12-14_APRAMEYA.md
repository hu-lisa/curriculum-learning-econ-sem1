# Aprameya: December 14, 7 p.m. Teams meeting

## What to bring today

The group chat confirms 7 p.m. on Teams. The work discussed is an experiment
based on a previously presented paper, with preliminary results and material for
one cohesive poster. Bring a method explanation, results, limitations and next
steps. The chat does not assign you a new paper presentation or a particular
poster section. The final submission discussed includes code, a poster and a
notebook; the exact final deadline should be confirmed together because the chat
contains conflicting dates.

Your experiment is implemented and tested on your own branch,
`aprameya/componentwise-boosting`. Shared pipeline code and defaults are unchanged.

## Your contribution and the shared question

**Question:** Which auxiliary economic time series help forecast U.S. industrial
production, and does a principled selection rule help more than random selection?

Your paper is Buchen and Wohlrabe (2011), *Forecasting with many predictors:
Is boosting a viable alternative?*, Economics Letters 113(1), 16–18.
[Published paper](https://doi.org/10.1016/j.econlet.2011.05.040) ·
[Open working paper](https://epub.ub.uni-muenchen.de/11788/1/masterfile_boosting.pdf).

The paper uses componentwise linear boosting: repeatedly fit the current forecast
residual to individual lagged predictors, choose the best residual fit and add a
small fraction of that fit. Repeated selections are allowed. Shrinkage and early
stopping control overfitting. Its original industrial-production experiment uses
multiple horizons and recursive forecasts; cross-validation stopping performs
better than AIC stopping in that application.

Our implementation retains that residual-update mechanism and adds an explicit
adaptation: sum the training-error reductions for each indicator's lags to obtain
a series ranking. Feed the top-ranked series into the shared neural pipeline.
Also evaluate the fitted linear boosting forecast separately. The ranking is a
forecast-relevance score, not a calibrated difficulty measure or a curriculum
schedule. A future curriculum could introduce series in this order, but that is
not tested here.

## Alignment with the teammates' branches

Reviewed branches on December 14:

| Person | Contribution | Relationship to yours |
|---|---|---|
| Lisa, `lisa-dtw` | DTW similarity, group alignment and selection-size experiments | Similarity-based selection versus your target-supervised residual selection |
| Jayden, `jayden-instancespace` | Time-series feature map; nearest and coverage selectors | Feature similarity/diversity versus conditional predictive relevance |
| Fardin, `fardin-pca+hierarchical_pooling` | PCA/LASSO selection, redundancy filters and factor experiments | Another supervised/compression approach; boosting uses small repeated residual updates |

The common theme is economic-series selection for INDPRO forecasting with
benchmarks and interpretable selections. Settings already differ across the team.
Lisa's current design uses pooled SmallMLP, training through 1999 and testing
2008–2024; Jayden's pilot uses pooled training and the older shared date split;
Fardin's standalone study uses a September vintage and a different split/horizon.
Your study uses covariates and TimeXer because a predictor-selection paper needs
the indicators to be available as model inputs. **Do not compare these raw errors
across people as if only the selector changed.** Propose one matched pooled trial
for all selectors, and a separate matched covariate trial where appropriate.

## Exact experiment

- Pinned November 2026 FRED-MD vintage; INDPRO monthly log growth.
- Training 1960–2004, validation 2005–2014, test 2015–2024: 120 test months.
- Existing shared cleaning, transformations, benchmarks and raw-target scoring.
- 121 eligible auxiliary indicators. Twelve lags each, including target history:
  1,464 candidate lag features and 528 usable training responses.
- Boosting step size 0.1. Three chronological expanding-window folds wholly
  inside training choose among 0–200 iterations. They choose **64 updates**, using
  **28 auxiliary series**. No target-lag update is selected in this fitted path.
- Full-training preprocessing precedes these internal folds; standardization is
  refitted inside each fold. This is not a full nested preprocessing backtest.
- For neural comparisons, fixed TimeXer settings across every selector, 12-month
  history, one-month horizon, at most 30 epochs, patience 10, target MAE stopping.
  Three training seeds, k=5 and k=10; three random memberships at each size.
- **45 fits completed:** 36 intended conditions plus 9 random-all controls added
  automatically by the shared planner to match the `all` subset size. Those nine
  have identical full-pool membership and are not nine independent random sets.
- k was not selected from test errors. Within boosting, mean validation MAE
  favors k=5 (0.004339 versus 0.004376 for k=10). Show the complete grid.

## Results you can present

Linear boosting test RMSE is **0.016486**, versus **0.016474** for AR(3):
essentially a tie, 0.07% higher error. Validation RMSE is 0.007163 versus 0.007184.
The test Diebold–Mariano comparison against AR gives p≈0.991, offering no evidence
of improvement. This is a fixed-coefficient adaptation, not the paper's full
recursive replication.

Neural results below average each fitted model's test error, not an ensemble:

| Inputs to the same TimeXer | Fits | Mean test RMSE | Mean test MAE |
|---|---:|---:|---:|
| INDPRO only | 3 | 0.016594 | 0.007584 |
| Boosting top 5 | 3 | 0.016729 | 0.008226 |
| Boosting top 10 | 3 | 0.016669 | 0.007844 |
| Correlation top 5 | 3 | 0.016605 | 0.007663 |
| Correlation top 10 | 3 | 0.016403 | 0.007483 |
| Random 5 | 9 | 0.016511 | 0.007631 |
| Random 10 | 9 | 0.016608 | 0.007709 |
| All 121 | 3 | 0.016555 | 0.007584 |

**Interpretation:** boosting selection did not improve the neural forecast in this
pilot. Its top-five RMSE is about 0.8% above target-only and 1.3% above random-five.
Correlation-ten has the lowest mean test RMSE among these conditions, but this is
a small preliminary comparison, not evidence of a universally best method.
Three random draws and three training seeds are limited replication; the nine
random-five fits are crossed memberships and seeds, not nine independent datasets.

## Economic interpretation

The first five indicators are TB3SMFFM (Treasury–federal-funds spread), NDMANEMP
(nondurable manufacturing employment), MANEMP (manufacturing employment), M2REAL
(real money supply), and CLAIMSx (initial unemployment claims). Those choices are
plausible signals of financing conditions, factory activity, liquidity and labor
market conditions. This is an economic interpretation of a statistical ranking,
not evidence that these variables cause production changes. Correlated indicators
can substitute for one another, making individual ranks unstable.

The test period contains only two recession months. The linear forecast has lower
expansion RMSE than AR but higher recession RMSE; those two observations cannot
support a general claim about recession forecasting. The revised vintage and
assumed availability of lagged indicators also prevent a real-time deployment claim.

## What went wrong and what to try next

The training residual ranking did not transfer into better neural test forecasts.
Possible explanations to test are correlated/redundant selections, differences
between a linear selector and nonlinear forecast model, and changes in predictive
relationships between the training and test periods. None is established by this
pilot. Keep the negative result on the poster.

Next steps: agree common splits, role, model and training budget; evaluate all
selectors under those matched settings; increase random memberships and seeds;
check rolling refits and additional targets/horizons; test redundancy restrictions
and stability of selected indicators. A later ordering experiment could compare
boosting rank against reverse and random orders with the same final data and
training budget.

## A roughly one-minute update you can say

“I implemented the boosting method from Buchen and Wohlrabe. Our shared question
is whether choosing auxiliary macroeconomic series improves industrial-production
forecasts compared with random series or just the target's history. Boosting
repeatedly finds the lagged predictor that best explains the current residual and
adds a small update. I used training-only chronological cross-validation to stop
it, which selected 64 updates. I also converted the reductions in residual error
into a series ranking for the shared pipeline.

“I completed 45 neural fits with the same TimeXer settings across the comparisons.
The linear boosting forecast essentially tied AR. The boosting-selected five and
ten series did not beat target-only or equal-size random selections on average.
The selected indicators include manufacturing employment, claims and interest-rate
spreads, so the ranking has a plausible economic interpretation, but that did not
translate into a forecast gain here. My trial uses indicators as inputs, whereas
the pooled trials use them as extra training examples. For the poster, I think we
should show the common selection question and these preliminary findings, then
agree a matched setup before directly comparing our methods.”

## Poster text ready to adapt

**Methodology:** Componentwise L2 boosting selects lagged macroeconomic predictors
through repeated shrunken residual regressions. Training-only chronological
cross-validation selects the number of updates. Summed residual-error reductions
rank auxiliary series for a fixed neural forecaster. Compare target-only,
correlation, equal-size random and full-pool controls on identical dates.

**Results:** On INDPRO, linear boosting and AR have nearly identical test RMSE
(0.016486 and 0.016474). Boosting-ranked covariates fail to improve the neural
forecast in this preliminary experiment. Economically plausible selections alone
do not guarantee better out-of-sample accuracy.

**Limitations:** One target, one revised vintage, a fixed training split, a small
neural budget and limited repetitions. Team trials differ in model, role and dates;
their raw errors should not be treated as a matched selector comparison.

## Evidence and reproduction

- [Frozen design](experiments/boosting-v1.md)
- [Results, plots and saved predictions](../outputs/analysis/boosting/)
- [Linear scores and provenance](../outputs/analysis/boosting/linear_reference/reference_results.json)
- [Per-fit neural table](../outputs/analysis/boosting/neural_run_table.csv)
- [Full verification record](../outputs/analysis/boosting/verification.txt)

Use the repo's editable install, `pip install -e '.[dev]'`, with BasicTS 1.1.0.
Commands run from the repository root:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q
python scripts/boosting_reference.py configs/experiments/boosting_indpro_preliminary.yaml
python scripts/run.py configs/experiments/boosting_indpro_preliminary.yaml
python scripts/report.py boosting_indpro_preliminary
python scripts/boosting_archive.py
```

Observed verification: 271 tests passed, one optional test skipped; two smoke fits
and all 45 preliminary fits completed. Every archived prediction CSV is checked
independently against its reported RMSE and MAE. Code used for the experiment:
`343a65c`. Raw checkpoints stay local; per-fit configs, predictions, selections,
scores and provenance are committed. The implementation adapts the paper to this
pipeline and does not reproduce its historical dataset or recursive evaluation.
