# DTW view comparison: dtw_v1_q2_indpro (levels) vs dtw_v1t_q2_indpro (transformed)

**Exploratory.** Design: `docs/experiments/dtw-v1t.md`. The pre-registered rules apply within each experiment; this file only sets their outputs side by side, with no new tests. Tables only; no interpretation.

## Summary

This comparison is exploratory: it puts the two experiments' existing outputs side by side and makes no new significance claims. Top-k overlap with correlation at k = 5, 10, 20: DTW-levels 4 of 5, 5 of 10, 10 of 20; DTW-transformed 5 of 5, 10 of 10, 15 of 20. DTW-levels vs DTW-transformed: 4 of 5, 5 of 10, 11 of 20. Spearman correlation of the full rankings: dtw_levels vs dtw_transformed 0.073; dtw_levels vs correlation 0.037; dtw_transformed vs correlation 0.746. F4 (overall): best_k 1 (v1) vs 10 (v1t); cutoff_1se 3 vs 15; dtw_stops_beating_random 5 vs 5. F4 (covid_excluded): best_k 40 (v1) vs 10 (v1t); cutoff_1se 40 vs 30; dtw_stops_beating_random 1 vs 1. Overall, DTW-levels has mean test RMSE below AR at 0 of 13 k values and DTW-transformed at 2 of 13.

## Cutoff rule F4, both experiments

| experiment | period | best_k | cutoff_1se | detrimental_from | dtw_stops_beating_random | best_rmse_mean | best_rmse_se |
|---|---|---|---|---|---|---|---|
| dtw_v1_q2_indpro | overall | 1 | 3 | none | 5 | 0.01366 | 5.2456e-05 |
| dtw_v1_q2_indpro | covid_excluded | 40 | 40 | none | 1 | 0.00669 | 1.6977e-05 |
| dtw_v1t_q2_indpro | overall | 10 | 15 | none | 5 | 0.01345 | 6.8420e-05 |
| dtw_v1t_q2_indpro | covid_excluded | 10 | 30 | none | 1 | 0.00668 | 3.7794e-05 |

## Top-k overlap (count)

| k | dtw_levels vs correlation | dtw_levels vs dtw_transformed | dtw_transformed vs correlation |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 1 | 1 | 2 |
| 3 | 2 | 2 | 3 |
| 5 | 4 | 4 | 5 |
| 7 | 5 | 5 | 7 |
| 10 | 5 | 5 | 10 |
| 15 | 8 | 8 | 15 |
| 20 | 10 | 11 | 15 |
| 30 | 16 | 15 | 21 |
| 40 | 21 | 19 | 28 |
| 60 | 24 | 26 | 49 |
| 80 | 44 | 45 | 68 |

## Top-k overlap (Jaccard)

| k | dtw_levels vs correlation | dtw_levels vs dtw_transformed | dtw_transformed vs correlation |
|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 |
| 2 | 0.333 | 0.333 | 1.000 |
| 3 | 0.500 | 0.500 | 1.000 |
| 5 | 0.667 | 0.667 | 1.000 |
| 7 | 0.556 | 0.556 | 1.000 |
| 10 | 0.333 | 0.333 | 1.000 |
| 15 | 0.364 | 0.364 | 1.000 |
| 20 | 0.333 | 0.379 | 0.600 |
| 30 | 0.364 | 0.333 | 0.538 |
| 40 | 0.356 | 0.311 | 0.538 |
| 60 | 0.250 | 0.277 | 0.690 |
| 80 | 0.379 | 0.391 | 0.739 |

## Spearman correlation of the full rankings

| pair | spearman_full |
|---|---|
| dtw_levels vs dtw_transformed | 0.073 |
| dtw_levels vs correlation | 0.037 |
| dtw_transformed vs correlation | 0.746 |

## Mean test RMSE by k: overall

target_only 0.01368; AR 0.01352. Random-k: 10th–90th percentile of the 20 draws' mean RMSE (v1t runs).

| k | n_selected | dtw_levels | dtw_transformed | correlation | random_p10 | random_p90 |
|---|---|---|---|---|---|---|
| 1 | 1 | 0.01366 | 0.01366 | 0.01366 | 0.01369 | 0.01415 |
| 2 | 2 | 0.01366 | 0.01366 | 0.01366 | 0.01369 | 0.01435 |
| 3 | 3 | 0.01367 | 0.01366 | 0.01366 | 0.01369 | 0.01421 |
| 5 | 5 | 0.01375 | 0.01366 | 0.01366 | 0.01365 | 0.01419 |
| 7 | 7 | 0.01380 | 0.01362 | 0.01362 | 0.01364 | 0.01417 |
| 10 | 10 | 0.01384 | 0.01345 | 0.01345 | 0.01362 | 0.01409 |
| 15 | 15 | 0.01381 | 0.01349 | 0.01349 | 0.01370 | 0.01422 |
| 20 | 20 | 0.01390 | 0.01358 | 0.01357 | 0.01377 | 0.01411 |
| 30 | 30 | 0.01395 | 0.01356 | 0.01368 | 0.01379 | 0.01405 |
| 40 | 40 | 0.01407 | 0.01362 | 0.01374 | 0.01376 | 0.01406 |
| 60 | 60 | 0.01422 | 0.01366 | 0.01378 | 0.01376 | 0.01398 |
| 80 | 80 | 0.01408 | 0.01375 | 0.01371 | 0.01377 | 0.01392 |
| all | 121 | 0.01386 | 0.01386 | 0.01386 | 0.01386 | 0.01386 |

## Mean test RMSE by k: covid_excluded

target_only 0.00687; AR 0.00682. Random-k: 10th–90th percentile of the 20 draws' mean RMSE (v1t runs).

| k | n_selected | dtw_levels | dtw_transformed | correlation | random_p10 | random_p90 |
|---|---|---|---|---|---|---|
| 1 | 1 | 0.00685 | 0.00685 | 0.00685 | 0.00681 | 0.00719 |
| 2 | 2 | 0.00683 | 0.00685 | 0.00685 | 0.00672 | 0.00726 |
| 3 | 3 | 0.00684 | 0.00683 | 0.00683 | 0.00674 | 0.00728 |
| 5 | 5 | 0.00685 | 0.00684 | 0.00684 | 0.00671 | 0.00707 |
| 7 | 7 | 0.00685 | 0.00685 | 0.00685 | 0.00666 | 0.00692 |
| 10 | 10 | 0.00681 | 0.00668 | 0.00668 | 0.00670 | 0.00691 |
| 15 | 15 | 0.00671 | 0.00672 | 0.00672 | 0.00670 | 0.00689 |
| 20 | 20 | 0.00670 | 0.00671 | 0.00672 | 0.00671 | 0.00690 |
| 30 | 30 | 0.00674 | 0.00670 | 0.00667 | 0.00672 | 0.00685 |
| 40 | 40 | 0.00669 | 0.00676 | 0.00670 | 0.00676 | 0.00686 |
| 60 | 60 | 0.00691 | 0.00675 | 0.00682 | 0.00675 | 0.00683 |
| 80 | 80 | 0.00680 | 0.00679 | 0.00679 | 0.00675 | 0.00681 |
| all | 121 | 0.00676 | 0.00676 | 0.00676 | 0.00676 | 0.00676 |

## Top 40 of each ranking

No real/nominal column: the FRED-MD descriptions do not mark it reliably.

| rank | dtw_levels | dtw_levels_group | dtw_transformed | dtw_transformed_group | correlation | correlation_group |
|---|---|---|---|---|---|---|
| 1 | IPMANSICS | Output and income | IPMANSICS | Output and income | IPMANSICS | Output and income |
| 2 | IPFPNSS | Output and income | CUMFNS | Output and income | CUMFNS | Output and income |
| 3 | IPFINAL | Output and income | IPFPNSS | Output and income | IPFPNSS | Output and income |
| 4 | CMRMTSPLx | Consumption, orders and inventories | IPMAT | Output and income | IPMAT | Output and income |
| 5 | IPMAT | Output and income | IPFINAL | Output and income | IPFINAL | Output and income |
| 6 | IPCONGD | Output and income | IPDMAT | Output and income | IPDMAT | Output and income |
| 7 | W875RX1 | Output and income | IPCONGD | Output and income | IPCONGD | Output and income |
| 8 | RPI | Output and income | IPBUSEQ | Output and income | IPDCONGD | Output and income |
| 9 | PAYEMS | Labor market | IPDCONGD | Output and income | IPBUSEQ | Output and income |
| 10 | DPCERA3M086SBEA | Consumption, orders and inventories | USGOOD | Labor market | USGOOD | Labor market |
| 11 | IPDCONGD | Output and income | MANEMP | Labor market | MANEMP | Labor market |
| 12 | SRVPRD | Labor market | DMANEMP | Labor market | DMANEMP | Labor market |
| 13 | IPBUSEQ | Output and income | PAYEMS | Labor market | IPNMAT | Output and income |
| 14 | USCONS | Labor market | IPNMAT | Output and income | PAYEMS | Labor market |
| 15 | IPNCONGD | Output and income | NDMANEMP | Labor market | NDMANEMP | Labor market |
| 16 | CE16OV | Labor market | SRVPRD | Labor market | IPNCONGD | Output and income |
| 17 | USTPU | Labor market | USWTRADE | Labor market | ISRATIOx | Consumption, orders and inventories |
| 18 | AMDMNOx | Consumption, orders and inventories | USTRADE | Labor market | CMRMTSPLx | Consumption, orders and inventories |
| 19 | NONREVSL | Money and credit | HOUSTMW | Housing | UNRATE | Labor market |
| 20 | USTRADE | Labor market | W875RX1 | Output and income | HWIURATIO | Labor market |
| 21 | RETAILx | Consumption, orders and inventories | USCONS | Labor market | CLAIMSx | Labor market |
| 22 | USFIRE | Labor market | M2REAL | Money and credit | USCONS | Labor market |
| 23 | BUSLOANS | Money and credit | USTPU | Labor market | W875RX1 | Output and income |
| 24 | IPNMAT | Output and income | TB3SMFFM | Interest and exchange rates | USWTRADE | Labor market |
| 25 | USWTRADE | Labor market | TB6SMFFM | Interest and exchange rates | USTPU | Labor market |
| 26 | BOGMBASE | Money and credit | AMDMUOx | Consumption, orders and inventories | HWI | Labor market |
| 27 | CLF16OV | Labor market | T1YFFM | Interest and exchange rates | AWOTMAN | Labor market |
| 28 | BUSINVx | Consumption, orders and inventories | HWIURATIO | Labor market | AMDMNOx | Consumption, orders and inventories |
| 29 | M2SL | Money and credit | CONSPI | Money and credit | CES0600000007 | Labor market |
| 30 | USGOVT | Labor market | HOUST | Housing | HOUST | Housing |
| 31 | CES2000000008 | Labor market | RPI | Output and income | AWHMAN | Labor market |
| 32 | CES0600000008 | Labor market | PERMITMW | Housing | PERMITMW | Housing |
| 33 | CES3000000008 | Labor market | FEDFUNDS | Interest and exchange rates | PERMIT | Housing |
| 34 | IPDMAT | Output and income | S&P PE ratio | Stock market | SRVPRD | Labor market |
| 35 | CUSR0000SAS | Prices | COMPAPFFx | Interest and exchange rates | HOUSTMW | Housing |
| 36 | DSERRG3M086SBEA | Prices | BUSINVx | Consumption, orders and inventories | CE16OV | Labor market |
| 37 | CPIMEDSL | Prices | CES0600000007 | Labor market | HOUSTS | Housing |
| 38 | M2REAL | Money and credit | GS1 | Interest and exchange rates | USTRADE | Labor market |
| 39 | INVEST | Money and credit | TB6MS | Interest and exchange rates | RPI | Output and income |
| 40 | CPIAUCSL | Prices | S&P 500 | Stock market | TB3SMFFM | Interest and exchange rates |

## Files

`ranking_overlap.csv`, `neighbours_side_by_side.csv`, `cutoff_comparison.csv`, `rmse_vs_k_v1_vs_v1t.png`.
