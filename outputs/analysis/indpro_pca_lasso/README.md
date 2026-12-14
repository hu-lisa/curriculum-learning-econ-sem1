# Which auxiliary series help forecast industrial production?

**Fardin Ahmed · VIP Economics · December 14, 2026**

A simple correlation filter improved both PCA + LASSO and random selection. Once both used the same 0.40 absolute correlation cap, random selection had slightly lower test errors than either PCA selector. The difference from scaled PCA reversed on validation. The strongest recurring warning sign was high persistence in the auxiliary series.

## Main results

The target is monthly INDPRO log growth. Lower values are better. PatchTST receives 15 auxiliary series during pooled training and only INDPRO history when forecasting INDPRO. The direct regressions have access to macroeconomic indicators at forecast time.

| Method | Validation MSE | Validation MAE | Test MSE | Test MAE |
|---|---:|---:|---:|---:|
| INDPRO only | 0.001154501 | 0.018585568 | 0.000042329 | 0.005079060 |
| PCA + LASSO, no cap | 0.001134531 | 0.017947110 | 0.000040364 | 0.004997290 |
| Original random draws | 0.001070621 | 0.017201757 | 0.000037704 | 0.004832624 |
| PCA + LASSO, 0.40 cap | 0.001070500 | 0.017191307 | 0.000036988 | 0.004752076 |
| Five ordinary factors + LASSO, 0.40 cap | 0.001069156 | 0.016889569 | 0.000036951 | 0.004754563 |
| Five scaled factors + LASSO, 0.40 cap | 0.001051803 | 0.016722496 | 0.000036801 | 0.004745250 |
| Fresh random, no cap | 0.001054711 | 0.016888477 | 0.000036943 | 0.004774293 |
| Fresh random, 0.40 cap | 0.001054184 | 0.016792102 | 0.000036184 | 0.004722363 |
| Zero growth | 0.000889276 | 0.014474950 | 0.000030610 | 0.004369548 |
| AR(3) | 0.001105375 | 0.017069883 | 0.000034503 | 0.004762703 |
| Direct AR(3) + five ordinary factors | 0.001263388 | 0.017592417 | 0.000029548 | 0.004281562 |
| Direct AR(3) + five scaled factors | 0.001303504 | 0.018158683 | 0.000030047 | 0.004391532 |

The first random benchmark used one uncapped draw per seed. For the follow-up, five new random orderings were each crossed with five training seeds. For each order we took the first 15 series, then repeated the experiment accepting a series only if its absolute correlation with every previously accepted series was at most 0.40. The follow-up provides the more relevant random comparison for the capped selectors.

## What we learned

1. **Redundancy.** The original pool had mean absolute pairwise correlation 0.474 across 105 pairs. One principal component explained 55.8% of its standardized variance. Effective rank was 4.82 out of 15. The 0.40 cap lowered average absolute correlation to 0.160 and test MSE by 8.36%. It also changed which indicators and how much persistence entered the pool.
2. **Persistence.** In 15 matched sets with all three persistence groups available, the higher-persistence pools had 5.03% higher test MSE than the lower-persistence pools. The original pool had average first-order autocorrelation 0.483 versus 0.280 for INDPRO. The target-like group finished between the other two.
3. **Economic relevance.** With one PCA factor the target correlation multiplies every common score by the same number. The ranking therefore mostly reflects exposure to the common factor. Only S&P dividend yield and BAA had nonzero residual LASSO scores. In 20 matched pairs, stronger direct predictors increased test MSE by 0.23% and MAE by 0.16%. There was no consistent benefit.
4. **Scaled PCA.** Reweighting the predictors by their training-only predictive slopes and refitting residual LASSO gave 36 distinct nonzero coefficients with five factors, versus one with a single scaled factor. At the 0.40 cap, scaling five factors improved PatchTST test MSE by just 0.41% relative to five ordinary factors. A separate direct regression with five scaled factors beat zero growth by 12.13% MSE at one month. Its advantage disappeared with a one-month reporting delay. Ordinary factors gave better average errors across the three horizons. See [Huang et al. (2022)](https://doi.org/10.1287/mnsc.2021.4020) for the scaling method.
5. **Transfer.** Across 124 candidates, the rank correlation between direct predictive value and the ability of a 24-lag linear rule to transfer to INDPRO was −0.007. It increased to +0.376 with 24-month histories in both regressions. After 200 INDPRO batches we compared 20 further updates on each candidate against 20 more INDPRO updates, resetting model, optimizer and dropout state between branches. The most persistent quarter produced 52.5% larger forecasts by RMS and 30.85% higher MSE than the least persistent quarter. These short interventions differ from full pooled training.
6. **Matched neural comparisons.** In six sets of four pools, matched on persistence, redundancy and the common score, higher direct scores reduced test MSE by 0.67% and MAE by 0.006%. Higher linear transfer scores increased MSE by 1.69% and MAE by 0.84%. The direct effect reversed on validation.
7. **Random controls.** Applying the cap to fresh random draws reduced test MSE by 2.05% and MAE by 1.09%, with lower average errors in four of five orders. Those capped draws beat five-factor scaled PCA by 1.68% MSE and 0.48% MAE. The date-resampling intervals for both differences against scaled PCA include zero. Zero growth beat every pooled PatchTST strategy on average.

![Training redundancy and test forecast errors](patchtst/redundancy_vs_test_error.png)

## Scope and limitations

These are standalone exploratory experiments using the September 2026 FRED-MD vintage, training from January 1980 through December 2019, validation in 2020–2022 and testing in 2023–2025. Each split has 34 rolling origins and overlapping outcomes for months 1–3. Metrics average individual losses across origins, horizons and seeds. They do not score an ensemble. Mixed runs use 24 months of history, 200 target and 300 auxiliary updates, 32 windows per batch and seeds 0–4. The target-only control has 500 target updates.

All scores and selection inputs were estimated on training observations. The revised data, assumed release timing, repeated use of the same evaluation dates and small number of independent origins limit generalization. Six-origin block resampling measures date sensitivity conditional on the fitted models. This study used a different vintage, split, horizon and training schedule from the shared fredpipe defaults. It does not establish results for a hierarchical pooling model.

## Evidence and reproduction

| Question | Files |
|---|---|
| How redundant was the selected set? | [Heatmap](correlation_heatmap.png), [diagnostics](redundancy_summary.json), [candidate scores](threshold_sweep/candidate_scores.csv), [pool membership](threshold_sweep/sweep_pools.csv) |
| What changed across caps and persistence groups? | [Sweep](patchtst/means.csv), [matched triples](patchtst/complete_triples.csv), [historical cutoffs](persistence/persistence_by_cutoff.csv), [linear pilot](persistence/matched_linear_pilot.csv) |
| Did relevance or the two LASSO picks help? | [Matched comparisons](economic_relevance/contrasts.csv), [direct forecasts by group](economic_relevance/direct_means.csv) |
| Did scaled PCA help? | [All horizons](spca_refit/all_means.csv), [expanding-window and delay checks](spca_refit/one_month_scores.csv), [coefficients](spca_refit/scores.csv) |
| What transferred to the network? | [Candidate scores](transfer/candidates.csv), [short neural interventions](transfer/probe_correlations.csv), [full comparisons](transfer/contrasts.csv), [fresh random controls](transfer/random_check/contrasts.csv) |

See the [standalone study code and reproduction steps](../../../scripts/indpro_pca_lasso/README.md). The results directory contains analysis tables and plots. Raw fitted models and per-batch training files are excluded.
