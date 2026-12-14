# DTW experiment v1: Q2 cutoff (INDPRO)

Design: `docs/experiments/dtw-v1.md` (F4, H1–H7). Tables only; no interpretation.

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
| best_k | 1 |
| best_rmse_mean | 0.01366 |
| best_rmse_se | 5.2456e-05 |
| threshold | 0.01371 |
| cutoff_1se | 3 |
| detrimental_from |  |
| dtw_stops_beating_random | 5 |

## Cutoff rule F4, COVID excluded (secondary)

| item | value |
|---|---|
| best_k | 40 |
| best_rmse_mean | 0.00669 |
| best_rmse_se | 1.6977e-05 |
| threshold | 0.00670 |
| cutoff_1se | 40 |
| detrimental_from |  |
| dtw_stops_beating_random | 1 |

Rules: best_k: lowest mean test RMSE over seeds (k=0 = target_only); cutoff_1se: largest k with mean RMSE <= mean(best) + se(best), se = sd/sqrt(n_seeds); detrimental_from: smallest k > best_k worse than best_k: DM-HLN one-sided 5%, Holm over family 3; dtw_stops_beating_random: smallest k >= 1 where DTW mean RMSE is not below the random-k 10th percentile of draw means; covid_excluded: 2020-03..2021-06 dropped (secondary).

## RMSE by selector and k: overall

| selector | k | n_selected | draw | n_months | n_seeds | rmse_mean | rmse_sd | rmse_se | rel_rmse_ar | rmse_p10_draws | rmse_p90_draws |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dtw | 1 | 1.00000 | -1 | 204 | 10 | 0.01366 | 0.00017 | 5.2456e-05 | 1.00987 |  |  |
| dtw | 2 | 2.00000 | -1 | 204 | 10 | 0.01366 | 0.00016 | 5.0689e-05 | 1.01056 |  |  |
| dtw | 3 | 3.00000 | -1 | 204 | 10 | 0.01367 | 0.00014 | 4.3450e-05 | 1.01068 |  |  |
| dtw | 5 | 5.00000 | -1 | 204 | 10 | 0.01375 | 0.00013 | 4.0997e-05 | 1.01679 |  |  |
| dtw | 7 | 7.00000 | -1 | 204 | 10 | 0.01380 | 0.00011 | 3.3849e-05 | 1.02072 |  |  |
| dtw | 10 | 10.00000 | -1 | 204 | 10 | 0.01384 | 0.00012 | 3.8145e-05 | 1.02338 |  |  |
| dtw | 15 | 15.00000 | -1 | 204 | 10 | 0.01381 | 9.4403e-05 | 2.9853e-05 | 1.02117 |  |  |
| dtw | 20 | 20.00000 | -1 | 204 | 10 | 0.01390 | 8.9217e-05 | 2.8213e-05 | 1.02832 |  |  |
| dtw | 30 | 30.00000 | -1 | 204 | 10 | 0.01395 | 8.5629e-05 | 2.7078e-05 | 1.03142 |  |  |
| dtw | 40 | 40.00000 | -1 | 204 | 10 | 0.01407 | 9.8612e-05 | 3.1184e-05 | 1.04020 |  |  |
| dtw | 60 | 60.00000 | -1 | 204 | 10 | 0.01422 | 9.0711e-05 | 2.8685e-05 | 1.05178 |  |  |
| dtw | 80 | 80.00000 | -1 | 204 | 10 | 0.01408 | 7.9568e-05 | 2.5162e-05 | 1.04113 |  |  |
| dtw | all | 121.00000 | -1 | 204 | 10 | 0.01386 | 0.00010 | 3.3134e-05 | 1.02498 |  |  |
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
| dtw | 2 | 2.00000 | -1 | 20 | 10 | 0.03494 | 0.00046 | 0.00015 | 1.03716 |  |  |
| dtw | 3 | 3.00000 | -1 | 20 | 10 | 0.03491 | 0.00050 | 0.00016 | 1.03638 |  |  |
| dtw | 5 | 5.00000 | -1 | 20 | 10 | 0.03504 | 0.00047 | 0.00015 | 1.04012 |  |  |
| dtw | 7 | 7.00000 | -1 | 20 | 10 | 0.03491 | 0.00047 | 0.00015 | 1.03645 |  |  |
| dtw | 10 | 10.00000 | -1 | 20 | 10 | 0.03486 | 0.00042 | 0.00013 | 1.03499 |  |  |
| dtw | 15 | 15.00000 | -1 | 20 | 10 | 0.03503 | 0.00031 | 9.8839e-05 | 1.03984 |  |  |
| dtw | 20 | 20.00000 | -1 | 20 | 10 | 0.03524 | 0.00023 | 7.1188e-05 | 1.04602 |  |  |
| dtw | 30 | 30.00000 | -1 | 20 | 10 | 0.03493 | 0.00037 | 0.00012 | 1.03691 |  |  |
| dtw | 40 | 40.00000 | -1 | 20 | 10 | 0.03528 | 0.00041 | 0.00013 | 1.04739 |  |  |
| dtw | 60 | 60.00000 | -1 | 20 | 10 | 0.03585 | 0.00067 | 0.00021 | 1.06435 |  |  |
| dtw | 80 | 80.00000 | -1 | 20 | 10 | 0.03546 | 0.00050 | 0.00016 | 1.05275 |  |  |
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
| dtw | 2 | 2.00000 | -1 | 184 | 10 | 0.00862 | 0.00024 | 7.4516e-05 | 0.96749 |  |  |
| dtw | 3 | 3.00000 | -1 | 184 | 10 | 0.00863 | 0.00024 | 7.5783e-05 | 0.96902 |  |  |
| dtw | 5 | 5.00000 | -1 | 184 | 10 | 0.00872 | 0.00020 | 6.4461e-05 | 0.97916 |  |  |
| dtw | 7 | 7.00000 | -1 | 184 | 10 | 0.00887 | 0.00024 | 7.4770e-05 | 0.99540 |  |  |
| dtw | 10 | 10.00000 | -1 | 184 | 10 | 0.00895 | 0.00024 | 7.6780e-05 | 1.00474 |  |  |
| dtw | 15 | 15.00000 | -1 | 184 | 10 | 0.00883 | 0.00018 | 5.7496e-05 | 0.99128 |  |  |
| dtw | 20 | 20.00000 | -1 | 184 | 10 | 0.00891 | 0.00019 | 5.8823e-05 | 1.00003 |  |  |
| dtw | 30 | 30.00000 | -1 | 184 | 10 | 0.00911 | 0.00020 | 6.4552e-05 | 1.02258 |  |  |
| dtw | 40 | 40.00000 | -1 | 184 | 10 | 0.00916 | 0.00021 | 6.6572e-05 | 1.02863 |  |  |
| dtw | 60 | 60.00000 | -1 | 184 | 10 | 0.00919 | 0.00038 | 0.00012 | 1.03091 |  |  |
| dtw | 80 | 80.00000 | -1 | 184 | 10 | 0.00911 | 0.00021 | 6.6556e-05 | 1.02246 |  |  |
| dtw | all | 121.00000 | -1 | 184 | 10 | 0.00911 | 0.00021 | 6.7042e-05 | 1.02195 |  |  |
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
| dtw | 2 | 2.00000 | -1 | 188 | 10 | 0.00683 | 0.00011 | 3.4353e-05 | 1.00029 |  |  |
| dtw | 3 | 3.00000 | -1 | 188 | 10 | 0.00684 | 0.00011 | 3.5000e-05 | 1.00261 |  |  |
| dtw | 5 | 5.00000 | -1 | 188 | 10 | 0.00685 | 0.00013 | 4.1413e-05 | 1.00358 |  |  |
| dtw | 7 | 7.00000 | -1 | 188 | 10 | 0.00685 | 9.7675e-05 | 3.0888e-05 | 1.00387 |  |  |
| dtw | 10 | 10.00000 | -1 | 188 | 10 | 0.00681 | 8.3646e-05 | 2.6451e-05 | 0.99820 |  |  |
| dtw | 15 | 15.00000 | -1 | 188 | 10 | 0.00671 | 0.00013 | 4.1246e-05 | 0.98262 |  |  |
| dtw | 20 | 20.00000 | -1 | 188 | 10 | 0.00670 | 0.00012 | 3.6718e-05 | 0.98184 |  |  |
| dtw | 30 | 30.00000 | -1 | 188 | 10 | 0.00674 | 9.6917e-05 | 3.0648e-05 | 0.98824 |  |  |
| dtw | 40 | 40.00000 | -1 | 188 | 10 | 0.00669 | 5.3687e-05 | 1.6977e-05 | 0.97991 |  |  |
| dtw | 60 | 60.00000 | -1 | 188 | 10 | 0.00691 | 0.00019 | 6.0845e-05 | 1.01294 |  |  |
| dtw | 80 | 80.00000 | -1 | 188 | 10 | 0.00680 | 8.8236e-05 | 2.7903e-05 | 0.99623 |  |  |
| dtw | all | 121.00000 | -1 | 188 | 10 | 0.00676 | 0.00011 | 3.3791e-05 | 0.99108 |  |  |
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
| 1 dtw vs target_only | overall | 2 | dtw k=2 vs target_only | 204 | -0.1251 | two-sided | 0.9006 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 2 | dtw k=2 vs mean of 20 random draws | 204 | -0.8907 | two-sided | 0.3741 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 3 | dtw k=3 vs target_only | 204 | -0.4688 | two-sided | 0.6397 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 3 | dtw k=3 vs mean of 20 random draws | 204 | -1.0953 | two-sided | 0.2747 | 0.9500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 5 | dtw k=5 vs target_only | 204 | 0.3236 | two-sided | 0.7466 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 5 | dtw k=5 vs mean of 20 random draws | 204 | -0.5155 | two-sided | 0.6067 | 0.7000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 7 | dtw k=7 vs target_only | 204 | 0.7771 | two-sided | 0.4380 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 7 | dtw k=7 vs mean of 20 random draws | 204 | 0.3394 | two-sided | 0.7347 | 0.4000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 10 | dtw k=10 vs target_only | 204 | 0.9646 | two-sided | 0.3359 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 10 | dtw k=10 vs mean of 20 random draws | 204 | 1.1075 | two-sided | 0.2694 | 0.4500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 15 | dtw k=15 vs target_only | 204 | 0.8177 | two-sided | 0.4145 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 15 | dtw k=15 vs mean of 20 random draws | 204 | -0.4573 | two-sided | 0.6480 | 0.6000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 20 | dtw k=20 vs target_only | 204 | 1.0583 | two-sided | 0.2912 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 20 | dtw k=20 vs mean of 20 random draws | 204 | 0.8254 | two-sided | 0.4101 | 0.3000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 30 | dtw k=30 vs target_only | 204 | 1.1508 | two-sided | 0.2512 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 30 | dtw k=30 vs mean of 20 random draws | 204 | 1.4186 | two-sided | 0.1575 | 0.3500 | 1.0000 | no |
| 1 dtw vs target_only | overall | 40 | dtw k=40 vs target_only | 204 | 1.2921 | two-sided | 0.1978 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 40 | dtw k=40 vs mean of 20 random draws | 204 | 1.3447 | two-sided | 0.1802 | 0.1000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 60 | dtw k=60 vs target_only | 204 | 1.4369 | two-sided | 0.1523 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 60 | dtw k=60 vs mean of 20 random draws | 204 | 1.3923 | two-sided | 0.1654 | 0.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | 80 | dtw k=80 vs target_only | 204 | 1.3357 | two-sided | 0.1831 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | 80 | dtw k=80 vs mean of 20 random draws | 204 | 1.2793 | two-sided | 0.2023 | 0.0000 | 1.0000 | no |
| 1 dtw vs target_only | overall | all | dtw k=all vs target_only | 204 | 0.8235 | two-sided | 0.4112 |  | 1.0000 | no |
| 2 dtw vs random_k | overall | all | dtw k=all vs mean of 20 random draws | 204 | 0.4608 | two-sided | 0.6454 | 0.5000 | 1.0000 | no |
| 3 best_k vs larger k | overall | 2 | dtw k=2 worse than best k=1 | 204 | 0.4519 | greater | 0.3259 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 3 | dtw k=3 worse than best k=1 | 204 | -0.2929 | greater | 0.6150 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 5 | dtw k=5 worse than best k=1 | 204 | 0.4627 | greater | 0.3220 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 7 | dtw k=7 worse than best k=1 | 204 | 0.9286 | greater | 0.1771 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 10 | dtw k=10 worse than best k=1 | 204 | 1.0768 | greater | 0.1414 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 15 | dtw k=15 worse than best k=1 | 204 | 0.9109 | greater | 0.1817 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 20 | dtw k=20 worse than best k=1 | 204 | 1.1154 | greater | 0.1330 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 30 | dtw k=30 worse than best k=1 | 204 | 1.2171 | greater | 0.1125 |  | 1.0000 | no |
| 3 best_k vs larger k | overall | 40 | dtw k=40 worse than best k=1 | 204 | 1.3186 | greater | 0.0944 |  | 0.9764 | no |
| 3 best_k vs larger k | overall | 60 | dtw k=60 worse than best k=1 | 204 | 1.4443 | greater | 0.0751 |  | 0.9012 | no |
| 3 best_k vs larger k | overall | 80 | dtw k=80 worse than best k=1 | 204 | 1.3531 | greater | 0.0888 |  | 0.9764 | no |
| 3 best_k vs larger k | overall | all | dtw k=all worse than best k=1 | 204 | 0.9274 | greater | 0.1774 |  | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 1 | dtw k=1 vs target_only | 188 | -1.0109 | two-sided | 0.3134 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 1 | dtw k=1 vs mean of 20 random draws | 188 | -0.3061 | two-sided | 0.7599 | 0.7500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 2 | dtw k=2 vs target_only | 188 | -1.4892 | two-sided | 0.1381 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 2 | dtw k=2 vs mean of 20 random draws | 188 | -0.1870 | two-sided | 0.8519 | 0.7500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 3 | dtw k=3 vs target_only | 188 | -1.5927 | two-sided | 0.1129 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 3 | dtw k=3 vs mean of 20 random draws | 188 | -0.1084 | two-sided | 0.9138 | 0.6000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 5 | dtw k=5 vs target_only | 188 | -0.4418 | two-sided | 0.6591 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 5 | dtw k=5 vs mean of 20 random draws | 188 | 0.9958 | two-sided | 0.3206 | 0.3500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 7 | dtw k=7 vs target_only | 188 | -0.0913 | two-sided | 0.9274 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 7 | dtw k=7 vs mean of 20 random draws | 188 | 1.6957 | two-sided | 0.0916 | 0.3500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 10 | dtw k=10 vs target_only | 188 | -0.3889 | two-sided | 0.6978 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 10 | dtw k=10 vs mean of 20 random draws | 188 | 1.6588 | two-sided | 0.0988 | 0.3000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 15 | dtw k=15 vs target_only | 188 | -1.5253 | two-sided | 0.1289 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 15 | dtw k=15 vs mean of 20 random draws | 188 | 0.2105 | two-sided | 0.8335 | 0.8500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 20 | dtw k=20 vs target_only | 188 | -1.3219 | two-sided | 0.1878 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 20 | dtw k=20 vs mean of 20 random draws | 188 | 0.0335 | two-sided | 0.9733 | 0.9000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 30 | dtw k=30 vs target_only | 188 | -1.0014 | two-sided | 0.3179 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 30 | dtw k=30 vs mean of 20 random draws | 188 | 0.1702 | two-sided | 0.8650 | 0.8500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 40 | dtw k=40 vs target_only | 188 | -1.1511 | two-sided | 0.2512 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 40 | dtw k=40 vs mean of 20 random draws | 188 | -0.2560 | two-sided | 0.7982 | 1.0000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 60 | dtw k=60 vs target_only | 188 | 0.2727 | two-sided | 0.7854 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 60 | dtw k=60 vs mean of 20 random draws | 188 | 0.6875 | two-sided | 0.4926 | 0.0500 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | 80 | dtw k=80 vs target_only | 188 | -0.2935 | two-sided | 0.7694 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | 80 | dtw k=80 vs mean of 20 random draws | 188 | 0.4223 | two-sided | 0.6733 | 0.2000 | 1.0000 | no |
| 1 dtw vs target_only | covid_excluded | all | dtw k=all vs target_only | 188 | -0.5752 | two-sided | 0.5659 |  | 1.0000 | no |
| 2 dtw vs random_k | covid_excluded | all | dtw k=all vs mean of 20 random draws | 188 | -0.0038 | two-sided | 0.9970 | 0.3500 | 1.0000 | no |
| 3 best_k vs larger k | covid_excluded | 60 | dtw k=60 worse than best k=40 | 188 | 1.8848 | greater | 0.0305 |  | 0.0915 | no |
| 3 best_k vs larger k | covid_excluded | 80 | dtw k=80 worse than best k=40 | 188 | 1.8851 | greater | 0.0305 |  | 0.0915 | no |
| 3 best_k vs larger k | covid_excluded | all | dtw k=all worse than best k=40 | 188 | 0.2272 | greater | 0.4103 |  | 0.4103 | no |
