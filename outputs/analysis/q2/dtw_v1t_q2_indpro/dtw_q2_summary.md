# DTW experiment dtw_v1t_q2_indpro: Q2 cutoff (INDPRO)

Analysis rules: `docs/experiments/dtw-v1.md` F4, H1–H7 (DTW follow-ups such as dtw-v1t.md keep them unchanged). Tables only; no interpretation.

## Runs

| item | value |
|---|---|
| in_run_list | 2890 |
| with_predictions | 2890 |
| missing_predictions | 0 |
| runs: all | 10 |
| runs: correlation | 130 |
| runs: dtw | 130 |
| runs: random_k | 2600 |
| runs: same_group | 10 |
| runs: target_only | 10 |

## Cutoff rule F4, overall (primary)

| item | value |
|---|---|
| best_k | 10 |
| best_rmse_mean | 0.01345 |
| best_rmse_se | 6.8420e-05 |
| threshold | 0.01352 |
| cutoff_1se | 15 |
| detrimental_from |  |
| dtw_stops_beating_random | 5 |

## Cutoff rule F4, COVID excluded (secondary)

| item | value |
|---|---|
| best_k | 10 |
| best_rmse_mean | 0.00668 |
| best_rmse_se | 3.7794e-05 |
| threshold | 0.00672 |
| cutoff_1se | 30 |
| detrimental_from |  |
| dtw_stops_beating_random | 1 |

Rules: best_k: lowest mean test RMSE over seeds (k=0 = target_only); cutoff_1se: largest k with mean RMSE <= mean(best) + se(best), se = sd/sqrt(n_seeds); detrimental_from: smallest k > best_k worse than best_k: DM-HLN one-sided 5%, Holm over family 3; dtw_stops_beating_random: smallest k >= 1 where DTW mean RMSE is not below the random-k 10th percentile of draw means; covid_excluded: 2020-03..2021-06 dropped (secondary).

## RMSE by selector and k: overall

| selector | k | n_selected | draw | n_months | n_seeds | rmse_mean | rmse_sd | rmse_se | rel_rmse_ar | rmse_p10_draws | rmse_p90_draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dtw | 1 | 1.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.2456e-05 | 1.00987 |  |  |
| dtw | 2 | 2.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.2758e-05 | 1.01022 |  |  |
| dtw | 3 | 3.00000 | -1 | 204 | 10 | 0.01366 | 0.00016 | 4.9578e-05 | 1.01052 |  |  |
| dtw | 5 | 5.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.3931e-05 | 1.01000 |  |  |
| dtw | 7 | 7.00000 | -1 | 204 | 10 | 0.01362 | 0.00019 | 5.8940e-05 | 1.00755 |  |  |
| dtw | 10 | 10.00000 | -1 | 204 | 10 | 0.01345 | 0.00022 | 6.8420e-05 | 0.99504 |  |  |
| dtw | 15 | 15.00000 | -1 | 204 | 10 | 0.01349 | 0.00024 | 7.5387e-05 | 0.99779 |  |  |
| dtw | 20 | 20.00000 | -1 | 204 | 10 | 0.01358 | 0.00019 | 6.0638e-05 | 1.00417 |  |  |
| dtw | 30 | 30.00000 | -1 | 204 | 10 | 0.01356 | 0.00022 | 6.8056e-05 | 1.00301 |  |  |
| dtw | 40 | 40.00000 | -1 | 204 | 10 | 0.01362 | 0.00016 | 5.1361e-05 | 1.00724 |  |  |
| dtw | 60 | 60.00000 | -1 | 204 | 10 | 0.01366 | 0.00015 | 4.6027e-05 | 1.01031 |  |  |
| dtw | 80 | 80.00000 | -1 | 204 | 10 | 0.01375 | 8.3512e-05 | 2.6409e-05 | 1.01691 |  |  |
| dtw | all | 121.00000 | -1 | 204 | 10 | 0.01386 | 0.00010 | 3.3153e-05 | 1.02499 |  |  |
| correlation | 1 | 1.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.2456e-05 | 1.00987 |  |  |
| correlation | 2 | 2.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.2758e-05 | 1.01022 |  |  |
| correlation | 3 | 3.00000 | -1 | 204 | 10 | 0.01366 | 0.00016 | 4.9578e-05 | 1.01052 |  |  |
| correlation | 5 | 5.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.3931e-05 | 1.01000 |  |  |
| correlation | 7 | 7.00000 | -1 | 204 | 10 | 0.01362 | 0.00019 | 5.8940e-05 | 1.00755 |  |  |
| correlation | 10 | 10.00000 | -1 | 204 | 10 | 0.01345 | 0.00022 | 6.8387e-05 | 0.99505 |  |  |
| correlation | 15 | 15.00000 | -1 | 204 | 10 | 0.01349 | 0.00024 | 7.5379e-05 | 0.99779 |  |  |
| correlation | 20 | 20.00000 | -1 | 204 | 10 | 0.01357 | 0.00021 | 6.6803e-05 | 1.00358 |  |  |
| correlation | 30 | 30.00000 | -1 | 204 | 10 | 0.01368 | 0.00016 | 4.9569e-05 | 1.01191 |  |  |
| correlation | 40 | 40.00000 | -1 | 204 | 10 | 0.01374 | 0.00011 | 3.6360e-05 | 1.01627 |  |  |
| correlation | 60 | 60.00000 | -1 | 204 | 10 | 0.01378 | 8.1064e-05 | 2.5635e-05 | 1.01919 |  |  |
| correlation | 80 | 80.00000 | -1 | 204 | 10 | 0.01371 | 0.00012 | 3.7961e-05 | 1.01419 |  |  |
| correlation | all | 121.00000 | -1 | 204 | 10 | 0.01386 | 0.00010 | 3.3194e-05 | 1.02498 |  |  |
| same_group | sub | 15.00000 | -1 | 204 | 10 | 0.01367 | 0.00012 | 3.8432e-05 | 1.01107 |  |  |
| target_only | 0 | 0.00000 | -1 | 204 | 10 | 0.01368 | 0.00017 | 5.3125e-05 | 1.01171 |  |  |
| all | sub | 121.00000 | -1 | 204 | 10 | 0.01386 | 0.00010 | 3.3147e-05 | 1.02498 |  |  |
| random_k | 1 | 1.00000 | across_draws | 204 | 200 | 0.01389 | 0.00022 |  | 1.02753 | 0.01369 | 0.01415 |
| random_k | 2 | 2.00000 | across_draws | 204 | 200 | 0.01393 | 0.00026 |  | 1.03038 | 0.01369 | 0.01435 |
| random_k | 3 | 3.00000 | across_draws | 204 | 200 | 0.01394 | 0.00027 |  | 1.03119 | 0.01369 | 0.01421 |
| random_k | 5 | 5.00000 | across_draws | 204 | 200 | 0.01391 | 0.00022 |  | 1.02858 | 0.01365 | 0.01419 |
| random_k | 7 | 7.00000 | across_draws | 204 | 200 | 0.01387 | 0.00023 |  | 1.02591 | 0.01364 | 0.01417 |
| random_k | 10 | 10.00000 | across_draws | 204 | 200 | 0.01385 | 0.00018 |  | 1.02452 | 0.01362 | 0.01409 |
| random_k | 15 | 15.00000 | across_draws | 204 | 200 | 0.01392 | 0.00020 |  | 1.02941 | 0.01370 | 0.01422 |
| random_k | 20 | 20.00000 | across_draws | 204 | 200 | 0.01390 | 0.00014 |  | 1.02821 | 0.01377 | 0.01411 |
| random_k | 30 | 30.00000 | across_draws | 204 | 200 | 0.01389 | 0.00013 |  | 1.02715 | 0.01379 | 0.01405 |
| random_k | 40 | 40.00000 | across_draws | 204 | 200 | 0.01389 | 0.00012 |  | 1.02690 | 0.01376 | 0.01406 |
| random_k | 60 | 60.00000 | across_draws | 204 | 200 | 0.01387 | 9.3189e-05 |  | 1.02574 | 0.01376 | 0.01398 |
| random_k | 80 | 80.00000 | across_draws | 204 | 200 | 0.01386 | 6.7968e-05 |  | 1.02508 | 0.01377 | 0.01392 |
| random_k | all | 121.00000 | across_draws | 204 | 200 | 0.01386 | 9.9829e-08 |  | 1.02498 | 0.01386 | 0.01386 |

## RMSE by selector and k: recession

| selector | k | n_selected | draw | n_months | n_seeds | rmse_mean | rmse_sd | rmse_se | rel_rmse_ar | rmse_p10_draws | rmse_p90_draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dtw | 1 | 1.00000 | -1 | 20 | 10 | 0.03499 | 0.00038 | 0.00012 | 1.03870 |  |  |
| dtw | 2 | 2.00000 | -1 | 20 | 10 | 0.03500 | 0.00035 | 0.00011 | 1.03918 |  |  |
| dtw | 3 | 3.00000 | -1 | 20 | 10 | 0.03496 | 0.00047 | 0.00015 | 1.03773 |  |  |
| dtw | 5 | 5.00000 | -1 | 20 | 10 | 0.03497 | 0.00054 | 0.00017 | 1.03819 |  |  |
| dtw | 7 | 7.00000 | -1 | 20 | 10 | 0.03503 | 0.00054 | 0.00017 | 1.04003 |  |  |
| dtw | 10 | 10.00000 | -1 | 20 | 10 | 0.03465 | 0.00044 | 0.00014 | 1.02879 |  |  |
| dtw | 15 | 15.00000 | -1 | 20 | 10 | 0.03461 | 0.00045 | 0.00014 | 1.02758 |  |  |
| dtw | 20 | 20.00000 | -1 | 20 | 10 | 0.03457 | 0.00044 | 0.00014 | 1.02625 |  |  |
| dtw | 30 | 30.00000 | -1 | 20 | 10 | 0.03442 | 0.00037 | 0.00012 | 1.02175 |  |  |
| dtw | 40 | 40.00000 | -1 | 20 | 10 | 0.03436 | 0.00035 | 0.00011 | 1.02015 |  |  |
| dtw | 60 | 60.00000 | -1 | 20 | 10 | 0.03434 | 0.00036 | 0.00011 | 1.01944 |  |  |
| dtw | 80 | 80.00000 | -1 | 20 | 10 | 0.03431 | 0.00045 | 0.00014 | 1.01852 |  |  |
| dtw | all | 121.00000 | -1 | 20 | 10 | 0.03459 | 0.00048 | 0.00015 | 1.02673 |  |  |
| correlation | 1 | 1.00000 | -1 | 20 | 10 | 0.03499 | 0.00038 | 0.00012 | 1.03870 |  |  |
| correlation | 2 | 2.00000 | -1 | 20 | 10 | 0.03500 | 0.00035 | 0.00011 | 1.03918 |  |  |
| correlation | 3 | 3.00000 | -1 | 20 | 10 | 0.03496 | 0.00047 | 0.00015 | 1.03773 |  |  |
| correlation | 5 | 5.00000 | -1 | 20 | 10 | 0.03497 | 0.00054 | 0.00017 | 1.03819 |  |  |
| correlation | 7 | 7.00000 | -1 | 20 | 10 | 0.03503 | 0.00054 | 0.00017 | 1.04003 |  |  |
| correlation | 10 | 10.00000 | -1 | 20 | 10 | 0.03465 | 0.00044 | 0.00014 | 1.02879 |  |  |
| correlation | 15 | 15.00000 | -1 | 20 | 10 | 0.03461 | 0.00045 | 0.00014 | 1.02758 |  |  |
| correlation | 20 | 20.00000 | -1 | 20 | 10 | 0.03476 | 0.00042 | 0.00013 | 1.03206 |  |  |
| correlation | 30 | 30.00000 | -1 | 20 | 10 | 0.03471 | 0.00035 | 0.00011 | 1.03040 |  |  |
| correlation | 40 | 40.00000 | -1 | 20 | 10 | 0.03442 | 0.00041 | 0.00013 | 1.02173 |  |  |
| correlation | 60 | 60.00000 | -1 | 20 | 10 | 0.03439 | 0.00040 | 0.00013 | 1.02086 |  |  |
| correlation | 80 | 80.00000 | -1 | 20 | 10 | 0.03434 | 0.00041 | 0.00013 | 1.01952 |  |  |
| correlation | all | 121.00000 | -1 | 20 | 10 | 0.03458 | 0.00048 | 0.00015 | 1.02672 |  |  |
| same_group | sub | 15.00000 | -1 | 20 | 10 | 0.03501 | 0.00054 | 0.00017 | 1.03942 |  |  |
| target_only | 0 | 0.00000 | -1 | 20 | 10 | 0.03510 | 0.00036 | 0.00011 | 1.04187 |  |  |
| all | sub | 121.00000 | -1 | 20 | 10 | 0.03458 | 0.00048 | 0.00015 | 1.02672 |  |  |
| random_k | 1 | 1.00000 | across_draws | 20 | 200 | 0.03552 | 0.00062 |  | 1.05454 | 0.03474 | 0.03620 |
| random_k | 2 | 2.00000 | across_draws | 20 | 200 | 0.03554 | 0.00087 |  | 1.05496 | 0.03465 | 0.03700 |
| random_k | 3 | 3.00000 | across_draws | 20 | 200 | 0.03549 | 0.00095 |  | 1.05353 | 0.03458 | 0.03645 |
| random_k | 5 | 5.00000 | across_draws | 20 | 200 | 0.03516 | 0.00069 |  | 1.04391 | 0.03431 | 0.03616 |
| random_k | 7 | 7.00000 | across_draws | 20 | 200 | 0.03492 | 0.00066 |  | 1.03657 | 0.03424 | 0.03578 |
| random_k | 10 | 10.00000 | across_draws | 20 | 200 | 0.03480 | 0.00053 |  | 1.03309 | 0.03412 | 0.03540 |
| random_k | 15 | 15.00000 | across_draws | 20 | 200 | 0.03486 | 0.00050 |  | 1.03497 | 0.03437 | 0.03529 |
| random_k | 20 | 20.00000 | across_draws | 20 | 200 | 0.03472 | 0.00037 |  | 1.03070 | 0.03436 | 0.03518 |
| random_k | 30 | 30.00000 | across_draws | 20 | 200 | 0.03468 | 0.00033 |  | 1.02966 | 0.03435 | 0.03519 |
| random_k | 40 | 40.00000 | across_draws | 20 | 200 | 0.03467 | 0.00025 |  | 1.02936 | 0.03438 | 0.03495 |
| random_k | 60 | 60.00000 | across_draws | 20 | 200 | 0.03468 | 0.00022 |  | 1.02949 | 0.03442 | 0.03497 |
| random_k | 80 | 80.00000 | across_draws | 20 | 200 | 0.03463 | 0.00020 |  | 1.02815 | 0.03444 | 0.03484 |
| random_k | all | 121.00000 | across_draws | 20 | 200 | 0.03459 | 5.6170e-06 |  | 1.02676 | 0.03458 | 0.03459 |

## RMSE by selector and k: expansion

| selector | k | n_selected | draw | n_months | n_seeds | rmse_mean | rmse_sd | rmse_se | rel_rmse_ar | rmse_p10_draws | rmse_p90_draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dtw | 1 | 1.00000 | -1 | 184 | 10 | 0.00858 | 0.00026 | 8.1235e-05 | 0.96305 |  |  |
| dtw | 2 | 2.00000 | -1 | 184 | 10 | 0.00858 | 0.00025 | 7.7664e-05 | 0.96324 |  |  |
| dtw | 3 | 3.00000 | -1 | 184 | 10 | 0.00861 | 0.00025 | 7.8606e-05 | 0.96639 |  |  |
| dtw | 5 | 5.00000 | -1 | 184 | 10 | 0.00859 | 0.00023 | 7.2597e-05 | 0.96426 |  |  |
| dtw | 7 | 7.00000 | -1 | 184 | 10 | 0.00851 | 0.00020 | 6.3328e-05 | 0.95470 |  |  |
| dtw | 10 | 10.00000 | -1 | 184 | 10 | 0.00838 | 0.00023 | 7.3001e-05 | 0.94007 |  |  |
| dtw | 15 | 15.00000 | -1 | 184 | 10 | 0.00846 | 0.00028 | 8.9424e-05 | 0.94941 |  |  |
| dtw | 20 | 20.00000 | -1 | 184 | 10 | 0.00863 | 0.00020 | 6.2815e-05 | 0.96875 |  |  |
| dtw | 30 | 30.00000 | -1 | 184 | 10 | 0.00867 | 0.00028 | 8.7475e-05 | 0.97295 |  |  |
| dtw | 40 | 40.00000 | -1 | 184 | 10 | 0.00879 | 0.00025 | 7.7779e-05 | 0.98658 |  |  |
| dtw | 60 | 60.00000 | -1 | 184 | 10 | 0.00887 | 0.00017 | 5.4070e-05 | 0.99584 |  |  |
| dtw | 80 | 80.00000 | -1 | 184 | 10 | 0.00904 | 0.00015 | 4.6287e-05 | 1.01422 |  |  |
| dtw | all | 121.00000 | -1 | 184 | 10 | 0.00911 | 0.00021 | 6.7052e-05 | 1.02196 |  |  |
| correlation | 1 | 1.00000 | -1 | 184 | 10 | 0.00858 | 0.00026 | 8.1235e-05 | 0.96305 |  |  |
| correlation | 2 | 2.00000 | -1 | 184 | 10 | 0.00858 | 0.00025 | 7.7664e-05 | 0.96324 |  |  |
| correlation | 3 | 3.00000 | -1 | 184 | 10 | 0.00861 | 0.00025 | 7.8606e-05 | 0.96639 |  |  |
| correlation | 5 | 5.00000 | -1 | 184 | 10 | 0.00859 | 0.00023 | 7.2597e-05 | 0.96426 |  |  |
| correlation | 7 | 7.00000 | -1 | 184 | 10 | 0.00851 | 0.00020 | 6.3328e-05 | 0.95470 |  |  |
| correlation | 10 | 10.00000 | -1 | 184 | 10 | 0.00838 | 0.00023 | 7.2945e-05 | 0.94009 |  |  |
| correlation | 15 | 15.00000 | -1 | 184 | 10 | 0.00846 | 0.00028 | 8.9387e-05 | 0.94941 |  |  |
| correlation | 20 | 20.00000 | -1 | 184 | 10 | 0.00853 | 0.00024 | 7.6909e-05 | 0.95749 |  |  |
| correlation | 30 | 30.00000 | -1 | 184 | 10 | 0.00875 | 0.00017 | 5.5204e-05 | 0.98241 |  |  |
| correlation | 40 | 40.00000 | -1 | 184 | 10 | 0.00898 | 0.00016 | 5.1608e-05 | 1.00756 |  |  |
| correlation | 60 | 60.00000 | -1 | 184 | 10 | 0.00906 | 0.00015 | 4.6171e-05 | 1.01642 |  |  |
| correlation | 80 | 80.00000 | -1 | 184 | 10 | 0.00896 | 0.00015 | 4.8530e-05 | 1.00571 |  |  |
| correlation | all | 121.00000 | -1 | 184 | 10 | 0.00911 | 0.00021 | 6.7053e-05 | 1.02197 |  |  |
| same_group | sub | 15.00000 | -1 | 184 | 10 | 0.00860 | 0.00019 | 6.0830e-05 | 0.96508 |  |  |
| target_only | 0 | 0.00000 | -1 | 184 | 10 | 0.00858 | 0.00026 | 8.2265e-05 | 0.96267 |  |  |
| all | sub | 121.00000 | -1 | 184 | 10 | 0.00911 | 0.00021 | 6.6994e-05 | 1.02195 |  |  |
| random_k | 1 | 1.00000 | across_draws | 184 | 200 | 0.00876 | 0.00021 |  | 0.98330 | 0.00843 | 0.00895 |
| random_k | 2 | 2.00000 | across_draws | 184 | 200 | 0.00882 | 0.00024 |  | 0.99011 | 0.00854 | 0.00906 |
| random_k | 3 | 3.00000 | across_draws | 184 | 200 | 0.00886 | 0.00022 |  | 0.99470 | 0.00863 | 0.00918 |
| random_k | 5 | 5.00000 | across_draws | 184 | 200 | 0.00894 | 0.00026 |  | 1.00342 | 0.00868 | 0.00934 |
| random_k | 7 | 7.00000 | across_draws | 184 | 200 | 0.00898 | 0.00026 |  | 1.00822 | 0.00868 | 0.00934 |
| random_k | 10 | 10.00000 | across_draws | 184 | 200 | 0.00900 | 0.00024 |  | 1.01026 | 0.00875 | 0.00927 |
| random_k | 15 | 15.00000 | across_draws | 184 | 200 | 0.00909 | 0.00024 |  | 1.01998 | 0.00886 | 0.00937 |
| random_k | 20 | 20.00000 | across_draws | 184 | 200 | 0.00912 | 0.00020 |  | 1.02364 | 0.00892 | 0.00933 |
| random_k | 30 | 30.00000 | across_draws | 184 | 200 | 0.00911 | 0.00015 |  | 1.02270 | 0.00897 | 0.00928 |
| random_k | 40 | 40.00000 | across_draws | 184 | 200 | 0.00911 | 0.00014 |  | 1.02258 | 0.00898 | 0.00929 |
| random_k | 60 | 60.00000 | across_draws | 184 | 200 | 0.00908 | 0.00012 |  | 1.01940 | 0.00894 | 0.00921 |
| random_k | 80 | 80.00000 | across_draws | 184 | 200 | 0.00909 | 9.9456e-05 |  | 1.01983 | 0.00897 | 0.00921 |
| random_k | all | 121.00000 | across_draws | 184 | 200 | 0.00910 | 2.4016e-06 |  | 1.02190 | 0.00911 | 0.00911 |

## RMSE by selector and k: covid_excluded

| selector | k | n_selected | draw | n_months | n_seeds | rmse_mean | rmse_sd | rmse_se | rel_rmse_ar | rmse_p10_draws | rmse_p90_draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dtw | 1 | 1.00000 | -1 | 188 | 10 | 0.00685 | 0.00010 | 3.2403e-05 | 1.00409 |  |  |
| dtw | 2 | 2.00000 | -1 | 188 | 10 | 0.00685 | 0.00010 | 3.2519e-05 | 1.00441 |  |  |
| dtw | 3 | 3.00000 | -1 | 188 | 10 | 0.00683 | 0.00011 | 3.3224e-05 | 1.00133 |  |  |
| dtw | 5 | 5.00000 | -1 | 188 | 10 | 0.00684 | 0.00011 | 3.4836e-05 | 1.00279 |  |  |
| dtw | 7 | 7.00000 | -1 | 188 | 10 | 0.00685 | 0.00011 | 3.3325e-05 | 1.00425 |  |  |
| dtw | 10 | 10.00000 | -1 | 188 | 10 | 0.00668 | 0.00012 | 3.7794e-05 | 0.97866 |  |  |
| dtw | 15 | 15.00000 | -1 | 188 | 10 | 0.00672 | 9.7157e-05 | 3.0724e-05 | 0.98508 |  |  |
| dtw | 20 | 20.00000 | -1 | 188 | 10 | 0.00671 | 9.7288e-05 | 3.0765e-05 | 0.98319 |  |  |
| dtw | 30 | 30.00000 | -1 | 188 | 10 | 0.00670 | 9.2060e-05 | 2.9112e-05 | 0.98153 |  |  |
| dtw | 40 | 40.00000 | -1 | 188 | 10 | 0.00676 | 9.5648e-05 | 3.0246e-05 | 0.99090 |  |  |
| dtw | 60 | 60.00000 | -1 | 188 | 10 | 0.00675 | 0.00011 | 3.6053e-05 | 0.98984 |  |  |
| dtw | 80 | 80.00000 | -1 | 188 | 10 | 0.00679 | 8.8449e-05 | 2.7970e-05 | 0.99565 |  |  |
| dtw | all | 121.00000 | -1 | 188 | 10 | 0.00676 | 0.00011 | 3.3789e-05 | 0.99108 |  |  |
| correlation | 1 | 1.00000 | -1 | 188 | 10 | 0.00685 | 0.00010 | 3.2403e-05 | 1.00409 |  |  |
| correlation | 2 | 2.00000 | -1 | 188 | 10 | 0.00685 | 0.00010 | 3.2519e-05 | 1.00441 |  |  |
| correlation | 3 | 3.00000 | -1 | 188 | 10 | 0.00683 | 0.00011 | 3.3224e-05 | 1.00133 |  |  |
| correlation | 5 | 5.00000 | -1 | 188 | 10 | 0.00684 | 0.00011 | 3.4836e-05 | 1.00279 |  |  |
| correlation | 7 | 7.00000 | -1 | 188 | 10 | 0.00685 | 0.00011 | 3.3325e-05 | 1.00425 |  |  |
| correlation | 10 | 10.00000 | -1 | 188 | 10 | 0.00668 | 0.00012 | 3.7795e-05 | 0.97866 |  |  |
| correlation | 15 | 15.00000 | -1 | 188 | 10 | 0.00672 | 9.7156e-05 | 3.0723e-05 | 0.98507 |  |  |
| correlation | 20 | 20.00000 | -1 | 188 | 10 | 0.00672 | 0.00010 | 3.3114e-05 | 0.98466 |  |  |
| correlation | 30 | 30.00000 | -1 | 188 | 10 | 0.00667 | 9.8309e-05 | 3.1088e-05 | 0.97798 |  |  |
| correlation | 40 | 40.00000 | -1 | 188 | 10 | 0.00670 | 0.00010 | 3.1902e-05 | 0.98141 |  |  |
| correlation | 60 | 60.00000 | -1 | 188 | 10 | 0.00682 | 0.00011 | 3.4057e-05 | 0.99900 |  |  |
| correlation | 80 | 80.00000 | -1 | 188 | 10 | 0.00679 | 8.7723e-05 | 2.7741e-05 | 0.99478 |  |  |
| correlation | all | 121.00000 | -1 | 188 | 10 | 0.00676 | 0.00011 | 3.3838e-05 | 0.99109 |  |  |
| same_group | sub | 15.00000 | -1 | 188 | 10 | 0.00685 | 9.9157e-05 | 3.1356e-05 | 1.00368 |  |  |
| target_only | 0 | 0.00000 | -1 | 188 | 10 | 0.00687 | 0.00011 | 3.3947e-05 | 1.00678 |  |  |
| all | sub | 121.00000 | -1 | 188 | 10 | 0.00676 | 0.00011 | 3.3803e-05 | 0.99107 |  |  |
| random_k | 1 | 1.00000 | across_draws | 188 | 200 | 0.00700 | 0.00015 |  | 1.02523 | 0.00681 | 0.00719 |
| random_k | 2 | 2.00000 | across_draws | 188 | 200 | 0.00698 | 0.00021 |  | 1.02255 | 0.00672 | 0.00726 |
| random_k | 3 | 3.00000 | across_draws | 188 | 200 | 0.00693 | 0.00023 |  | 1.01606 | 0.00674 | 0.00728 |
| random_k | 5 | 5.00000 | across_draws | 188 | 200 | 0.00685 | 0.00014 |  | 1.00312 | 0.00671 | 0.00707 |
| random_k | 7 | 7.00000 | across_draws | 188 | 200 | 0.00681 | 0.00013 |  | 0.99727 | 0.00666 | 0.00692 |
| random_k | 10 | 10.00000 | across_draws | 188 | 200 | 0.00681 | 0.00010 |  | 0.99777 | 0.00670 | 0.00691 |
| random_k | 15 | 15.00000 | across_draws | 188 | 200 | 0.00679 | 8.3011e-05 |  | 0.99434 | 0.00670 | 0.00689 |
| random_k | 20 | 20.00000 | across_draws | 188 | 200 | 0.00679 | 7.1626e-05 |  | 0.99467 | 0.00671 | 0.00690 |
| random_k | 30 | 30.00000 | across_draws | 188 | 200 | 0.00680 | 4.4984e-05 |  | 0.99591 | 0.00672 | 0.00685 |
| random_k | 40 | 40.00000 | across_draws | 188 | 200 | 0.00681 | 4.2724e-05 |  | 0.99725 | 0.00676 | 0.00686 |
| random_k | 60 | 60.00000 | across_draws | 188 | 200 | 0.00679 | 5.5710e-05 |  | 0.99565 | 0.00675 | 0.00683 |
| random_k | 80 | 80.00000 | across_draws | 188 | 200 | 0.00678 | 3.3783e-05 |  | 0.99417 | 0.00675 | 0.00681 |
| random_k | all | 121.00000 | across_draws | 188 | 200 | 0.00676 | 1.3646e-06 |  | 0.99112 | 0.00676 | 0.00676 |

Random-k rows are summaries across draws (`draw` = across_draws): mean, sd, 10th and 90th percentile of the draws' mean RMSE. Per-draw rows are in `by_selector_k.csv`.

## DM tests (HLN; Holm within family and period)

| family | period | k | comparison | n_months | dm_stat | alternative | p_raw | share_draws_above_dtw | p_holm | significant_5pct_holm |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 dtw vs target_only | overall | 1 | dtw k=1 vs target_only | 204 | -0.7814 | two-sided | 0.4355 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 1 | dtw k=1 vs mean of 20 random draws | 204 | -0.9492 | two-sided | 0.3437 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 2 | dtw k=2 vs target_only | 204 | -0.4588 | two-sided | 0.6469 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 2 | dtw k=2 vs mean of 20 random draws | 204 | -0.9144 | two-sided | 0.3616 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 3 | dtw k=3 vs target_only | 204 | -0.1464 | two-sided | 0.8837 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 3 | dtw k=3 vs mean of 20 random draws | 204 | -0.8908 | two-sided | 0.3741 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 5 | dtw k=5 vs target_only | 204 | -0.5116 | two-sided | 0.6095 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 5 | dtw k=5 vs mean of 20 random draws | 204 | -0.8901 | two-sided | 0.3745 | 0.8500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 7 | dtw k=7 vs target_only | 204 | -1.4566 | two-sided | 0.1468 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 7 | dtw k=7 vs mean of 20 random draws | 204 | -0.8691 | two-sided | 0.3858 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 10 | dtw k=10 vs target_only | 204 | -1.8031 | two-sided | 0.0729 |  | 0.9472 | no |
| 2 dtw vs random_k | overall | 10 | dtw k=10 vs mean of 20 random draws | 204 | -1.6691 | two-sided | 0.0966 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 15 | dtw k=15 vs target_only | 204 | -1.7270 | two-sided | 0.0857 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 15 | dtw k=15 vs mean of 20 random draws | 204 | -1.6028 | two-sided | 0.1105 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 20 | dtw k=20 vs target_only | 204 | -0.9239 | two-sided | 0.3566 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 20 | dtw k=20 vs mean of 20 random draws | 204 | -1.5833 | two-sided | 0.1149 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 30 | dtw k=30 vs target_only | 204 | -1.0201 | two-sided | 0.3089 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 30 | dtw k=30 vs mean of 20 random draws | 204 | -1.6079 | two-sided | 0.1094 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 40 | dtw k=40 vs target_only | 204 | -0.6727 | two-sided | 0.5019 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 40 | dtw k=40 vs mean of 20 random draws | 204 | -1.4899 | two-sided | 0.1378 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 60 | dtw k=60 vs target_only | 204 | -0.2033 | two-sided | 0.8391 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 60 | dtw k=60 vs mean of 20 random draws | 204 | -1.3521 | two-sided | 0.1779 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 80 | dtw k=80 vs target_only | 204 | 0.3591 | two-sided | 0.7199 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 80 | dtw k=80 vs mean of 20 random draws | 204 | -0.8485 | two-sided | 0.3972 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | all | dtw k=all vs target_only | 204 | 0.8237 | two-sided | 0.4111 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | all | dtw k=all vs mean of 20 random draws | 204 | 0.6206 | two-sided | 0.5356 | 0.3000 | 1.0000 | no |
| 3 best_k vs larger k | overall | 15 | dtw k=15 worse than best k=10 | 204 | 0.5657 | greater | 0.2861 |  | 0.3847 | no |
| 3 best_k vs larger k | overall | 20 | dtw k=20 worse than best k=10 | 204 | 1.3222 | greater | 0.0938 |  | 0.3752 | no |
| 3 best_k vs larger k | overall | 30 | dtw k=30 worse than best k=10 | 204 | 1.1380 | greater | 0.1282 |  | 0.3847 | no |
| 3 best_k vs larger k | overall | 40 | dtw k=40 worse than best k=10 | 204 | 1.1178 | greater | 0.1325 |  | 0.3847 | no |
| 3 best_k vs larger k | overall | 60 | dtw k=60 worse than best k=10 | 204 | 1.5245 | greater | 0.0645 |  | 0.3224 | no |
| 3 best_k vs larger k | overall | 80 | dtw k=80 worse than best k=10 | 204 | 1.6610 | greater | 0.0491 |  | 0.3017 | no |
| 3 best_k vs larger k | overall | all | dtw k=all worse than best k=10 | 204 | 1.7242 | greater | 0.0431 |  | 0.3017 | no |
| 1 dtw vs target_only | covid_excluded | 1 | dtw k=1 vs target_only | 188 | -1.0109 | two-sided | 0.3134 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 1 | dtw k=1 vs mean of 20 random draws | 188 | -0.3061 | two-sided | 0.7599 | 0.7500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 2 | dtw k=2 vs target_only | 188 | -0.6630 | two-sided | 0.5082 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 2 | dtw k=2 vs mean of 20 random draws | 188 | 0.2308 | two-sided | 0.8178 | 0.6500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 3 | dtw k=3 vs target_only | 188 | -1.2363 | two-sided | 0.2179 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 3 | dtw k=3 vs mean of 20 random draws | 188 | 0.5138 | two-sided | 0.6080 | 0.6000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 5 | dtw k=5 vs target_only | 188 | -1.5108 | two-sided | 0.1325 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 5 | dtw k=5 vs mean of 20 random draws | 188 | 1.2114 | two-sided | 0.2273 | 0.3500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 7 | dtw k=7 vs target_only | 188 | -0.9834 | two-sided | 0.3267 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 7 | dtw k=7 vs mean of 20 random draws | 188 | 1.4232 | two-sided | 0.1564 | 0.3000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 10 | dtw k=10 vs target_only | 188 | -1.9131 | two-sided | 0.0573 |  | 0.7444 | no |
| 2 dtw vs random_k | covid_excluded | 10 | dtw k=10 vs mean of 20 random draws | 188 | -0.6958 | two-sided | 0.4874 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 15 | dtw k=15 vs target_only | 188 | -1.4226 | two-sided | 0.1565 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 15 | dtw k=15 vs mean of 20 random draws | 188 | -0.3179 | two-sided | 0.7509 | 0.7500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 20 | dtw k=20 vs target_only | 188 | -1.3097 | two-sided | 0.1919 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 20 | dtw k=20 vs mean of 20 random draws | 188 | -0.4892 | two-sided | 0.6253 | 0.9000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 30 | dtw k=30 vs target_only | 188 | -1.2210 | two-sided | 0.2236 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 30 | dtw k=30 vs mean of 20 random draws | 188 | -0.9703 | two-sided | 0.3332 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 40 | dtw k=40 vs target_only | 188 | -0.9884 | two-sided | 0.3242 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 40 | dtw k=40 vs mean of 20 random draws | 188 | -0.3609 | two-sided | 0.7186 | 0.8500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 60 | dtw k=60 vs target_only | 188 | -0.8416 | two-sided | 0.4011 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 60 | dtw k=60 vs mean of 20 random draws | 188 | -0.4084 | two-sided | 0.6835 | 0.8000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 80 | dtw k=80 vs target_only | 188 | -0.4923 | two-sided | 0.6231 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 80 | dtw k=80 vs mean of 20 random draws | 188 | 0.2270 | two-sided | 0.8207 | 0.4000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | all | dtw k=all vs target_only | 188 | -0.5752 | two-sided | 0.5658 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | all | dtw k=all vs mean of 20 random draws | 188 | -0.0413 | two-sided | 0.9671 | 0.5500 | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 15 | dtw k=15 worse than best k=10 | 188 | 0.9210 | greater | 0.1791 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 20 | dtw k=20 worse than best k=10 | 188 | 0.6969 | greater | 0.2434 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 30 | dtw k=30 worse than best k=10 | 188 | 0.2521 | greater | 0.4006 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 40 | dtw k=40 worse than best k=10 | 188 | 0.9537 | greater | 0.1707 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 60 | dtw k=60 worse than best k=10 | 188 | 0.7996 | greater | 0.2125 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 80 | dtw k=80 worse than best k=10 | 188 | 1.0594 | greater | 0.1454 |  | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | all | dtw k=all worse than best k=10 | 188 | 0.9404 | greater | 0.1741 |  | 1.0000 | no |
