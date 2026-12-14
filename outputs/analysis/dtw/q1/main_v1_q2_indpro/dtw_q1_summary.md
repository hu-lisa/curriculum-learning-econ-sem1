# DTW experiment v1: Q1 group alignment

Design: `docs/experiments/dtw-v1.md` (rows A1, A4, B8, E1–E7). Training months only. Tables only; no interpretation.

## Setup

| item | value |
|---|---|
| experiment config | configs/experiments/main_v1_q2_indpro.yaml |
| vintage | data/raw/fred-md-2026-11.csv (sha256 78456359a2be…) |
| training months | 1960-01 to 1999-12 |
| series after cleaning | 122 |
| dropped by cleaning | 4 |
| DTW | view=levels, scaling=znorm, distance=franses_wiemann, fw_weights={'local': 1.0, 'global': 1.0}, fw_mode=diff, nonpositive=skip, window=12, normalize=n_plus_m, lookback_years=None |
| correlation distance | 1 − \|Pearson ρ\|, transformed view |
| permutations | 10000 (seed 0; labels shuffled, group sizes kept) |
| k for enrichment | 5, 10, 20 |
| largest DTW asymmetry \|d(a,b) − d(b,a)\| | 0  |
| largest correlation asymmetry | 2.22e-16 ('IPMAT', 'IPDMAT') |

Statistics: `own_group_share` (a) = share of the k nearest in the series' own group, mean over series; `within_between_ratio` (b) = mean within-group distance / mean between-group distance; `nn_agreement` (c) = share of series whose nearest series is in its own group. p = one-sided permutation p-value, (1 + #null at least as extreme) / (n_perm + 1); `alternative` gives the direction. `random_share` = (n_g − 1)/(n − 1) averaged over series.

## FRED-MD groups (E2, E3)

### All series

| measure | statistic | k | alternative | observed | perm_mean | perm_sd | p_value | random_share |
|---|---|---|---|---|---|---|---|---|
| dtw | own_group_share | 5 | greater | 0.6508 | 0.1538 | 0.0177 | 9.999e-05 | 0.1538 |
| dtw | own_group_share | 10 | greater | 0.5172 | 0.1538 | 0.0122 | 9.999e-05 | 0.1538 |
| dtw | own_group_share | 20 | greater | 0.3734 | 0.1538 | 0.0083 | 9.999e-05 | 0.1538 |
| dtw | nn_agreement | 1 | greater | 0.8115 | 0.1544 | 0.0395 | 9.999e-05 | 0.1538 |
| dtw | within_between_ratio |  | less | 0.7344 | 1.0003 | 0.0314 | 9.999e-05 |  |
| correlation | own_group_share | 5 | greater | 0.7967 | 0.1538 | 0.0174 | 9.999e-05 | 0.1538 |
| correlation | own_group_share | 10 | greater | 0.6492 | 0.1537 | 0.0124 | 9.999e-05 | 0.1538 |
| correlation | own_group_share | 20 | greater | 0.4463 | 0.1538 | 0.0087 | 9.999e-05 | 0.1538 |
| correlation | nn_agreement | 1 | greater | 0.9262 | 0.1539 | 0.0386 | 9.999e-05 | 0.1538 |
| correlation | within_between_ratio |  | less | 0.8018 | 1.0000 | 0.0078 | 9.999e-05 |  |

### Per label: dtw

| group | n | k5 obs | k5 perm | k5 p | k10 obs | k10 perm | k10 p | k20 obs | k20 perm | k20 p | nn obs | nn perm | nn p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 16 | 0.6625 | 0.1245 | 9.999e-05 | 0.5000 | 0.1242 | 9.999e-05 | 0.4063 | 0.1243 | 9.999e-05 | 0.8125 | 0.1243 | 9.999e-05 |
| 2 Labor market | 31 | 0.6710 | 0.2477 | 9.999e-05 | 0.5419 | 0.2480 | 9.999e-05 | 0.3677 | 0.2479 | 5.000e-04 | 0.8387 | 0.2477 | 9.999e-05 |
| 3 Housing | 10 | 0.8000 | 0.0740 | 9.999e-05 | 0.6400 | 0.0742 | 9.999e-05 | 0.4000 | 0.0740 | 9.999e-05 | 1.0000 | 0.0754 | 9.999e-05 |
| 4 Consumption, orders, inv. | 7 | 0.1143 | 0.0494 | 0.1257 | 0.1143 | 0.0495 | 0.0458 | 0.1143 | 0.0495 | 0.0131 | 0.1429 | 0.0504 | 0.2367 |
| 5 Money & credit | 13 | 0.3385 | 0.0992 | 4.000e-04 | 0.3308 | 0.0993 | 2.000e-04 | 0.2154 | 0.0992 | 7.999e-04 | 0.6923 | 0.1029 | 2.000e-04 |
| 6 Interest & FX rates | 21 | 0.8381 | 0.1658 | 9.999e-05 | 0.6095 | 0.1656 | 9.999e-05 | 0.3643 | 0.1653 | 9.999e-05 | 0.9524 | 0.1660 | 9.999e-05 |
| 7 Prices | 20 | 0.8500 | 0.1569 | 9.999e-05 | 0.6950 | 0.1569 | 9.999e-05 | 0.6175 | 0.1568 | 9.999e-05 | 0.9500 | 0.1571 | 9.999e-05 |
| 8 Stock market | 4 | 0.0500 | 0.0240 | 0.3041 | 0.0250 | 0.0241 | 0.5308 | 0.0125 | 0.0246 | 0.8291 | 0.2500 | 0.0246 | 0.0721 |

### Per label: correlation

| group | n | k5 obs | k5 perm | k5 p | k10 obs | k10 perm | k10 p | k20 obs | k20 perm | k20 p | nn obs | nn perm | nn p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 16 | 0.8750 | 0.1242 | 9.999e-05 | 0.7688 | 0.1238 | 9.999e-05 | 0.5125 | 0.1236 | 9.999e-05 | 1.0000 | 0.1244 | 9.999e-05 |
| 2 Labor market | 31 | 0.7613 | 0.2476 | 9.999e-05 | 0.6258 | 0.2477 | 9.999e-05 | 0.5145 | 0.2480 | 9.999e-05 | 0.8710 | 0.2476 | 9.999e-05 |
| 3 Housing | 10 | 1.0000 | 0.0746 | 9.999e-05 | 0.7700 | 0.0744 | 9.999e-05 | 0.4200 | 0.0744 | 9.999e-05 | 1.0000 | 0.0741 | 9.999e-05 |
| 4 Consumption, orders, inv. | 7 | 0.4571 | 0.0498 | 2.000e-04 | 0.2714 | 0.0498 | 2.000e-04 | 0.1643 | 0.0499 | 0.0012 | 0.7143 | 0.0488 | 3.000e-04 |
| 5 Money & credit | 13 | 0.4769 | 0.0994 | 9.999e-05 | 0.3154 | 0.0998 | 2.000e-04 | 0.2115 | 0.0994 | 0.0015 | 0.8462 | 0.1014 | 9.999e-05 |
| 6 Interest & FX rates | 21 | 0.9810 | 0.1654 | 9.999e-05 | 0.7714 | 0.1652 | 9.999e-05 | 0.4881 | 0.1652 | 9.999e-05 | 1.0000 | 0.1654 | 9.999e-05 |
| 7 Prices | 20 | 0.9100 | 0.1568 | 9.999e-05 | 0.8350 | 0.1569 | 9.999e-05 | 0.5675 | 0.1569 | 9.999e-05 | 1.0000 | 0.1570 | 9.999e-05 |
| 8 Stock market | 4 | 0.3500 | 0.0245 | 2.000e-04 | 0.2250 | 0.0248 | 5.999e-04 | 0.1500 | 0.0246 | 5.000e-04 | 0.7500 | 0.0234 | 4.000e-04 |

## Trend type from tcode (E7 i)

### All series

| measure | statistic | k | alternative | observed | perm_mean | perm_sd | p_value | random_share |
|---|---|---|---|---|---|---|---|---|
| dtw | own_group_share | 5 | greater | 0.8475 | 0.3856 | 0.0223 | 9.999e-05 | 0.3860 |
| dtw | own_group_share | 10 | greater | 0.7795 | 0.3859 | 0.0164 | 9.999e-05 | 0.3860 |
| dtw | own_group_share | 20 | greater | 0.6746 | 0.3859 | 0.0121 | 9.999e-05 | 0.3860 |
| dtw | nn_agreement | 1 | greater | 0.9262 | 0.3859 | 0.0488 | 9.999e-05 | 0.3860 |
| dtw | within_between_ratio |  | less | 0.7437 | 1.0006 | 0.0454 | 9.999e-05 |  |
| correlation | own_group_share | 5 | greater | 0.8475 | 0.3861 | 0.0245 | 9.999e-05 | 0.3860 |
| correlation | own_group_share | 10 | greater | 0.7811 | 0.3861 | 0.0188 | 9.999e-05 | 0.3860 |
| correlation | own_group_share | 20 | greater | 0.6549 | 0.3860 | 0.0152 | 9.999e-05 | 0.3860 |
| correlation | nn_agreement | 1 | greater | 0.9508 | 0.3854 | 0.0486 | 9.999e-05 | 0.3860 |
| correlation | within_between_ratio |  | less | 0.8831 | 1.0001 | 0.0101 | 9.999e-05 |  |

### Per label: dtw

| trend_type | n | k5 obs | k5 perm | k5 p | k10 obs | k10 perm | k10 p | k20 obs | k20 perm | k20 p | nn obs | nn perm | nn p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first difference | 67 | 0.8776 | 0.5450 | 9.999e-05 | 0.8224 | 0.5454 | 9.999e-05 | 0.7425 | 0.5455 | 9.999e-05 | 0.9104 | 0.5450 | 9.999e-05 |
| levels | 11 | 0.7091 | 0.0818 | 9.999e-05 | 0.4909 | 0.0823 | 9.999e-05 | 0.3000 | 0.0824 | 9.999e-05 | 0.9091 | 0.0819 | 9.999e-05 |
| other | 11 | 0.7273 | 0.0825 | 9.999e-05 | 0.5818 | 0.0826 | 9.999e-05 | 0.3636 | 0.0824 | 9.999e-05 | 0.9091 | 0.0834 | 9.999e-05 |
| second difference | 33 | 0.8727 | 0.2642 | 9.999e-05 | 0.8545 | 0.2643 | 9.999e-05 | 0.7652 | 0.2643 | 9.999e-05 | 0.9697 | 0.2650 | 9.999e-05 |

### Per label: correlation

| trend_type | n | k5 obs | k5 perm | k5 p | k10 obs | k10 perm | k10 p | k20 obs | k20 perm | k20 p | nn obs | nn perm | nn p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| first difference | 67 | 0.9164 | 0.5454 | 9.999e-05 | 0.8955 | 0.5455 | 9.999e-05 | 0.8433 | 0.5454 | 9.999e-05 | 0.9552 | 0.5447 | 9.999e-05 |
| levels | 11 | 0.8182 | 0.0824 | 9.999e-05 | 0.5909 | 0.0826 | 9.999e-05 | 0.3182 | 0.0827 | 9.999e-05 | 1.0000 | 0.0821 | 9.999e-05 |
| other | 11 | 0.9091 | 0.0831 | 9.999e-05 | 0.7000 | 0.0829 | 9.999e-05 | 0.3818 | 0.0828 | 9.999e-05 | 0.9091 | 0.0825 | 9.999e-05 |
| second difference | 33 | 0.6970 | 0.2647 | 9.999e-05 | 0.6394 | 0.2646 | 9.999e-05 | 0.4758 | 0.2646 | 9.999e-05 | 0.9394 | 0.2640 | 9.999e-05 |

## Nearest-neighbour group table (E6)

### dtw: counts

| series group \ NN group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 13 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 Labor market | 4 | 26 | 0 | 0 | 0 | 0 | 0 | 1 |
| 3 Housing | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| 4 Consumption, orders, inv. | 2 | 0 | 0 | 1 | 0 | 0 | 3 | 1 |
| 5 Money & credit | 1 | 0 | 0 | 0 | 9 | 1 | 2 | 0 |
| 6 Interest & FX rates | 0 | 0 | 0 | 0 | 1 | 20 | 0 | 0 |
| 7 Prices | 0 | 0 | 0 | 0 | 1 | 0 | 19 | 0 |
| 8 Stock market | 0 | 2 | 0 | 0 | 1 | 0 | 0 | 1 |

### dtw: row shares

| series group \ NN group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 0.812 | 0.188 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 Labor market | 0.129 | 0.839 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.032 |
| 3 Housing | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 4 Consumption, orders, inv. | 0.286 | 0.000 | 0.000 | 0.143 | 0.000 | 0.000 | 0.429 | 0.143 |
| 5 Money & credit | 0.077 | 0.000 | 0.000 | 0.000 | 0.692 | 0.077 | 0.154 | 0.000 |
| 6 Interest & FX rates | 0.000 | 0.000 | 0.000 | 0.000 | 0.048 | 0.952 | 0.000 | 0.000 |
| 7 Prices | 0.000 | 0.000 | 0.000 | 0.000 | 0.050 | 0.000 | 0.950 | 0.000 |
| 8 Stock market | 0.000 | 0.500 | 0.000 | 0.000 | 0.250 | 0.000 | 0.000 | 0.250 |

### correlation: counts

| series group \ NN group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 Labor market | 2 | 27 | 1 | 1 | 0 | 0 | 0 | 0 |
| 3 Housing | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| 4 Consumption, orders, inv. | 0 | 1 | 0 | 5 | 0 | 1 | 0 | 0 |
| 5 Money & credit | 1 | 0 | 0 | 0 | 11 | 1 | 0 | 0 |
| 6 Interest & FX rates | 0 | 0 | 0 | 0 | 0 | 21 | 0 | 0 |
| 7 Prices | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| 8 Stock market | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 3 |

### correlation: row shares

| series group \ NN group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1 Output & income | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 Labor market | 0.065 | 0.871 | 0.032 | 0.032 | 0.000 | 0.000 | 0.000 | 0.000 |
| 3 Housing | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 4 Consumption, orders, inv. | 0.000 | 0.143 | 0.000 | 0.714 | 0.000 | 0.143 | 0.000 | 0.000 |
| 5 Money & credit | 0.077 | 0.000 | 0.000 | 0.000 | 0.846 | 0.077 | 0.000 | 0.000 |
| 6 Interest & FX rates | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 7 Prices | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| 8 Stock market | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 0.000 | 0.750 |

## Cross-group nearest pairs (E6)

`dtw_avg_lag` > 0: the neighbour leads the series (months, average along the DTW path). `mutual`: each is the other's nearest series. Full lists with descriptions: `cross_group_pairs.csv`, `cross_group_pairs_corr.csv`.

### dtw (23 series)

| series | series_group | neighbour | neighbour_group | distance | dtw_avg_lag | mutual |
|---|---|---|---|---|---|---|
| BUSINVx | 4 Consumption, orders, inv. | DSERRG3M086SBEA | 7 Prices | 0.0344 | -3.9761 | no |
| M2SL | 5 Money & credit | DSERRG3M086SBEA | 7 Prices | 0.0404 | 0.7844 | no |
| DPCERA3M086SBEA | 4 Consumption, orders, inv. | RPI | 1 Output & income | 0.0404 | 0.6898 | no |
| CPIMEDSL | 7 Prices | INVEST | 5 Money & credit | 0.0572 | -5.8159 | no |
| RETAILx | 4 Consumption, orders, inv. | CPIMEDSL | 7 Prices | 0.0614 | -6.2306 | no |
| CMRMTSPLx | 4 Consumption, orders, inv. | IPMANSICS | 1 Output & income | 0.0619 | -0.2716 | no |
| M1SL | 5 Money & credit | CPIMEDSL | 7 Prices | 0.0639 | -5.9757 | no |
| IPNMAT | 1 Output & income | USGOVT | 2 Labor market | 0.0880 | -4.8519 | yes |
| USGOVT | 2 Labor market | IPNMAT | 1 Output & income | 0.0880 | 4.8519 | yes |
| AMDMUOx | 4 Consumption, orders, inv. | DNDGRG3M086SBEA | 7 Prices | 0.0944 | -0.8412 | no |
| M2REAL | 5 Money & credit | IPNMAT | 1 Output & income | 0.1513 | -6.2767 | no |
| USCONS | 2 Labor market | IPMANSICS | 1 Output & income | 0.1639 | 3.2369 | no |
| S&P 500 | 8 Stock market | DTCTHFNM | 5 Money & credit | 0.2277 | 10.3347 | no |
| IPFUELS | 1 Output & income | USGOVT | 2 Labor market | 0.2989 | 0.6673 | no |
| EXCAUSx | 6 Interest & FX rates | DTCOLNVHFNM | 5 Money & credit | 0.3758 | -5.8394 | no |
| CONSPI | 5 Money & credit | EXJPUSx | 6 Interest & FX rates | 0.4226 | -2.1536 | no |
| CES1021000001 | 2 Labor market | S&P div yield | 8 Stock market | 0.4699 | -0.3378 | yes |
| S&P div yield | 8 Stock market | CES1021000001 | 2 Labor market | 0.4699 | 0.3378 | yes |
| AWOTMAN | 2 Labor market | IPDCONGD | 1 Output & income | 0.5268 | -0.9396 | no |
| HWIURATIO | 2 Labor market | CUMFNS | 1 Output & income | 0.5295 | 4.5348 | yes |
| CUMFNS | 1 Output & income | HWIURATIO | 2 Labor market | 0.5295 | -4.5348 | yes |
| ISRATIOx | 4 Consumption, orders, inv. | S&P div yield | 8 Stock market | 0.8000 | 2.5395 | no |
| VIXCLSx | 8 Stock market | HWI | 2 Labor market | 1.1745 | 6.2974 | no |

### correlation (9 series)

| series | series_group | neighbour | neighbour_group | distance | dtw_avg_lag | mutual |
|---|---|---|---|---|---|---|
| USFIRE | 2 Labor market | HOUST | 3 Housing | 0.5113 | 5.3897 | no |
| BUSINVx | 4 Consumption, orders, inv. | BAAFFM | 6 Interest & FX rates | 0.5211 | -4.6612 | no |
| CLAIMSx | 2 Labor market | CUMFNS | 1 Output & income | 0.5518 | 9.4206 | no |
| AMDMUOx | 4 Consumption, orders, inv. | USWTRADE | 2 Labor market | 0.5808 | 7.5418 | no |
| M2REAL | 5 Money & credit | TB6SMFFM | 6 Interest & FX rates | 0.5902 | 0.5553 | no |
| VIXCLSx | 8 Stock market | TB3SMFFM | 6 Interest & FX rates | 0.6066 | -4.7725 | no |
| CONSPI | 5 Money & credit | RPI | 1 Output & income | 0.6198 | 0.8518 | no |
| AWOTMAN | 2 Labor market | CUMFNS | 1 Output & income | 0.6224 | 0.9475 | no |
| CES1021000001 | 2 Labor market | BUSINVx | 4 Consumption, orders, inv. | 0.7175 | -3.5041 | no |

## Leading and coincident indicators in cross-group pairs (E7 ii)

Pairs counted once (unordered). Expected share for a random pair of distinct series: 1 − ((n − m)/n)((n − m − 1)/(n − 1)), m = indicators kept.

| measure | role | n_indicators_kept | n_series | n_cross_group_pairs | n_pairs_with_indicator | observed_share | expected_share_random_pairs | indicators_in_pairs |
|---|---|---|---|---|---|---|---|---|
| dtw | coincident | 4 | 122 | 20 | 1 | 0.0500 | 0.0648 | CMRMTSPLx |
| dtw | leading | 5 | 122 | 20 | 1 | 0.0500 | 0.0806 | S&P 500 |
| dtw | leading or coincident | 9 | 122 | 20 | 2 | 0.1000 | 0.1427 | CMRMTSPLx;S&P 500 |
| correlation | coincident | 4 | 122 | 9 | 0 | 0.0000 | 0.0648 |  |
| correlation | leading | 5 | 122 | 9 | 1 | 0.1111 | 0.0806 | CLAIMSx |
| correlation | leading or coincident | 9 | 122 | 9 | 1 | 0.1111 | 0.1427 | CLAIMSx |

### Indicator list (`data/metadata/indicator_roles.csv`)

| mnemonic | role | group | in_vintage | kept | source |
|---|---|---|---|---|---|
| AWHMAN | leading | 2 Labor market | yes | yes | Conference Board LEI: average weekly hours, manufacturing (approximate FRED-MD mapping) |
| CLAIMSx | leading | 2 Labor market | yes | yes | Conference Board LEI: average weekly initial claims for unemployment insurance (approximate FRED-MD mapping; monthly) |
| ACOGNO | leading | 4 Consumption, orders, inv. | yes | no | Conference Board LEI: manufacturers' new orders, consumer goods and materials (approximate FRED-MD mapping) |
| ANDENOx | leading | 4 Consumption, orders, inv. | yes | no | Conference Board LEI: manufacturers' new orders, nondefense capital goods excl. aircraft (approximate FRED-MD mapping; includes aircraft) |
| PERMIT | leading | 3 Housing | yes | yes | Conference Board LEI: building permits, new private housing units (approximate FRED-MD mapping) |
| S&P 500 | leading | 8 Stock market | yes | yes | Conference Board LEI: stock prices, 500 common stocks (approximate FRED-MD mapping) |
| T10YFFM | leading | 6 Interest & FX rates | yes | yes | Conference Board LEI: interest rate spread, 10-year Treasury less federal funds (approximate FRED-MD mapping) |
| UMCSENTx | leading | 4 Consumption, orders, inv. | yes | no | Conference Board LEI: average consumer expectations for business conditions (approximate FRED-MD mapping; Michigan sentiment) |
| PAYEMS | coincident | 2 Labor market | yes | yes | Conference Board CEI: employees on nonagricultural payrolls (approximate FRED-MD mapping) |
| W875RX1 | coincident | 1 Output & income | yes | yes | Conference Board CEI: personal income less transfer payments (approximate FRED-MD mapping) |
| INDPRO | coincident | 1 Output & income | yes | yes | Conference Board CEI: industrial production (approximate FRED-MD mapping) |
| CMRMTSPLx | coincident | 4 Consumption, orders, inv. | yes | yes | Conference Board CEI: manufacturing and trade sales (approximate FRED-MD mapping) |

## Dropped by cleaning

| mnemonic | reason |
|---|---|
| ACOGNO | missing share in train 0.804 > 0.1 |
| ANDENOx | missing share in train 0.204 > 0.1 |
| TWEXAFEGSMTHx | missing share in train 0.327 > 0.1 |
| UMCSENTx | missing share in train 0.452 > 0.1 |

## Files

`dtw_matrix.csv`, `dtw_lag_matrix.csv` (row = target, column = candidate, positive = column leads), `corr_matrix.csv`, `alignment_stats.csv`, `nn_group_counts*.csv`, `nn_group_shares*.csv`, `cross_group_pairs*.csv`, `indicator_overlap.csv`, `dtw_matrix_heatmap.png`, `enrichment_by_group.png`, `q1_manifest.json`.
