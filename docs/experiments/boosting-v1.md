# Boosting v1: frozen preliminary design, 2026-12-14

Owner: Aprameya Tirupati. Source: Buchen and Wohlrabe (2011),
Forecasting with many predictors: Is boosting a viable alternative?, Economics Letters,
113(1), 16-18, https://doi.org/10.1016/j.econlet.2011.05.040.
Open working paper: https://epub.ub.uni-muenchen.de/11788/1/masterfile_boosting.pdf.

## Questions

1. Does a componentwise linear boosting forecast improve on the team's AR benchmark?
2. Do indicators ranked by boosting's residual-error reductions improve a shared
   covariate neural forecast relative to correlation, equal-size random sets, all
   candidates and target only?

These are separate comparisons. A useful selector need not make the best linear
forecaster. This is an adaptation and a preliminary experiment, not a reproduction
of the paper's dataset, recursive evaluation, or numerical results.

## Frozen decisions, before examining forecast errors

- Unchanged shared data preparation: committed November 2026 FRED-MD vintage;
  INDPRO target; all eligible candidates; training 1960-2004; validation 2005-2014;
  testing 2015-2024. Stationarity transformations, train-fitted outlier handling,
  missingness handling and raw transformed scoring truth come from fredpipe.
- Every response month uses lags 1-12 of INDPRO and of each candidate. Target
  history competes in boosting but is never returned as an auxiliary selection.
- Linear componentwise least-squares updates, shrinkage 0.1; stopping among 0-200
  updates chosen by three expanding-window CV folds entirely inside training.
  Scaling is fitted separately within each fold. Shared cleaning has already been
  fitted on the outer training sample; internal folds are not a new preprocessing
  backtest. Refit the selected number of updates on the complete training sample.
- Series ranking: sum the in-training SSE reductions attributed to its lag
  updates. This is predictive importance, not a causal effect. Zero-score ties
  are alphabetical, explicitly recorded, and not evidence of predictive value.
- Linear reference: fixed fitted coefficients, one-step forecasts from observed
  past values. Reuse the team's AR/mean/random-walk benchmarks and scoring.
- Neural adaptation: the same small TimeXer for every selection, covariates role,
  12 inputs -> one output; hidden size 32, four heads, FF width 64, one layer,
  patch length 12, dropout 0, RevIN off. Maximum 30 epochs, patience 10, CPU;
  all remaining training defaults unchanged. Training seeds 0, 1, 2.
- Selectors: boosting, correlation, random-k (three draws), all. Ranking k=0,5,10;
  the shared target-only k=0 is run once per seed. Total: 36 neural runs.
- Budget and model intentionally differ from Lisa's pooled SmallMLP experiment.
  Compare selectors within this experiment; do not pool cross-role model errors
  as if they isolate selection alone. This limited neural budget is preliminary.
- Report every completed condition. Select k on validation only; display test
  results for the prespecified grid without choosing a winning k from test.
- Summarize RMSE/MAE relative to AR, random-set dispersion and variability across
  training seeds; plot selected groups and coefficient/CV diagnostics. Raw
  predictions remain available. Recession scores have only two months, so no
  broad recession-performance claims.

## Commands

Use a Python >=3.10 environment with pip install -e '.[dev]'.

    python -m pytest -q tests/test_boosting.py tests/test_selector_contract.py
    python scripts/boosting_reference.py configs/experiments/boosting_indpro_preliminary.yaml
    python scripts/run.py configs/experiments/boosting_smoke.yaml
    python scripts/run.py configs/experiments/boosting_indpro_preliminary.yaml --dry-run
    python scripts/run.py configs/experiments/boosting_indpro_preliminary.yaml
    python scripts/report.py boosting_indpro_preliminary

For CPU work, setting OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and
VECLIB_MAXIMUM_THREADS=1 avoids oversubscription. The shared pipeline and
configs/defaults.yaml remain unchanged.
