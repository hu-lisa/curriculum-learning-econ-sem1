# AR slope sharing for INDPRO auxiliary selection

The selector tests how much a candidate's forecasting dynamics improve a simple
INDPRO forecast. Pooled DLinear receives the five highest-ranked series as extra
training series. Each INDPRO forecast takes 12 months of INDPRO history.

## Fit and rank candidates

For each candidate, standardize it and the target separately. Fit each series to its
own 12 lags with its own intercept. In the pair fit, each series contributes its
mean squared error.

| Selector | Constraint on the lag slopes |
|---|---|
| `ar_sharing` | Add a penalty of 0.5 times the squared distance between the two slope vectors |
| `ar_shared_slopes` | Enforce one common slope vector |

The pairwise penalty adapts the coefficient-sharing idea in Müller and Watson's
[*Forecasting Related Time Series*](https://www.princeton.edu/~umueller/RTS.pdf),
Section 3.2. The pilot fixes the sharing strength and fits least squares.

| Fit through | Score |
|---|---|
| December 1984 | 1985–1989 |
| December 1989 | 1990–1994 |
| December 1994 | 1995–1999 |
| December 1999 | 2000–2004 |

Each fold transforms the supplied training levels using the FRED-MD codes. Two
months of starting history can be consumed by the transforms. The 10-IQR outlier
threshold and scale use the fitting prefix. The regressions require at least
120 usable rows per series. The coefficients stay fixed within the scoring block
while the lag history moves forward one month at a time. Baselines and paired
models use the same observable target responses in the target's transformed units.

Rank candidates by the percent reduction in MAE versus target-only AR(12), keeping
zero and negative scores. The score combines all available months with equal
weight. The diagnostic compares the same forecasts with target-only ridge
($\lambda=0.5$ on the standardized slopes) and a forecast of zero INDPRO growth.

The vintage contains revisions, and the pipeline's supplied level view may already
contain forward fills. The backtest is conditional on the candidates eligible by
December 2004. The rankings are part of model selection and can overstate the
transfer gains to expect in later years.

## Run the selection check and pilot

From the repository root, use the project virtual environment with its dependencies
installed. A short output path helps Windows keep BasicTS paths within its limit.

~~~powershell
$pilot = "configs/experiments/ar_sharing_indpro_pilot.yaml"
$results = "C:/workspace/ar_pilot"
python scripts/inspect_ar_sharing.py $pilot --out "$results/selection_check"
python scripts/run.py $pilot --outputs $results --dry-run
python scripts/run.py $pilot --outputs $results
python scripts/report.py ar_sharing_indpro_pilot --outputs $results
~~~

The first command writes the full rankings, fold scores, baseline errors, exclusions
and top-five pool properties. Use the eligibility table to verify both AR methods
can score the same candidates available to the random and correlation controls.

The pilot has 120 DLinear fits. It crosses five training seeds with each AR policy,
correlation, target-only training and 20 random memberships. It inherits the pinned
November 2026 vintage, the 1960–2004 training period, 2005–2014 validation and
2015–2024 test dates. Compare the seed-paired MAE and MSE with random selection
and INDPRO-only training. The test benchmark file gives the target values for a
zero-growth comparison. Report each method's overlap, persistence and redundancy
alongside accuracy.

## Selection check on the pinned data

Both selectors scored all 121 available candidates on 240 identical months. The
two top-five pools share UEMP5TO14. Target-only AR scored 0.004037 MAE, ridge scored
0.003902 and zero growth scored 0.004558 in the historical selection periods.

| Method | Candidates beating AR | Candidates beating ridge | Best pair's MAE gain over AR | Best pair's gain over ridge |
|---|---:|---:|---:|---:|
| Partial sharing | 90 | 35 | 5.33% | 2.04% |
| Shared slopes | 82 | 43 | 6.56% | 3.31% |

| Pool | Top-five composition | Mean lag-one autocorrelation | Mean absolute pair correlation | Max absolute pair correlation |
|---|---|---:|---:|---:|
| Partial sharing | Labor market (3), prices (2) | −0.501 | 0.112 | 0.722 |
| Shared slopes | Labor market (5) | −0.027 | 0.146 | 0.299 |
| Correlation | Output and income (5) | 0.259 | 0.851 | 0.981 |
| Random, average across 20 draws | Varies | 0.179 | 0.127 | 0.412 |

The first table describes individual AR pairs on the selection dates. DLinear
transfer will be measured by the separate pilot on 2015–2024.
