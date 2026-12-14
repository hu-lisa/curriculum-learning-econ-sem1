# Choosing auxiliary series for INDPRO with PCA and residual LASSO

Both selectors return **15 original FRED-MD series** for pooled DLinear training.
The factors help choose those series. The model forecasts INDPRO from its own 12 monthly
observations, one month ahead. The experiment inherits the shared November 2026 vintage,
cleaning, training through 2004, validation in 2005–2014 and test in 2015–2024.

## Run from the repository root

Use the project virtual environment with the updated dependencies and the
[pinned vintage](../../data/raw/README.md). A short output directory on Windows keeps
BasicTS checkpoint and TensorBoard paths within Windows path limits.

~~~powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_pca_lasso.py tests/test_selector_contract.py
$root = "C:/workspace/pca"
python scripts/run.py configs/experiments/pca_lasso_indpro_baseline.yaml --outputs $root --dry-run
python scripts/run.py configs/experiments/pca_lasso_indpro.yaml --outputs $root --dry-run
~~~

Remove `--dry-run` to train. Build the report for each completed experiment with the same output root.

~~~powershell
python scripts/report.py pca_lasso_indpro_baseline --outputs $root
python scripts/report.py pca_lasso_indpro --outputs $root
~~~

| Experiment | Selection | Comparisons | Fits across five training seeds |
|---|---|---|---:|
| [Baseline](../../configs/experiments/pca_lasso_indpro_baseline.yaml) | One ordinary factor, uncapped | Target alone, correlation, 20 random draws | 115 |
| [Capped comparison](../../configs/experiments/pca_lasso_indpro.yaml) | Five ordinary or five scaled factors, cap 0.40 | Target alone, correlation, 20 random draws with and without the cap | 220 |

Compare the two five-factor methods with `random_capped` to test whether their scores help
beyond redundancy control. Compare `random_capped` with `random_k` at the same draw and
training seed to isolate the filter. Comparing the one-factor baseline with the five-factor
methods changes both factor count and cap.

## How the selectors work

1. Take the cleaned training panel and exclude the target, constant columns and nonfinite candidates.
   Standardize each candidate. For `scaled_pca_lasso`, multiply each column by its regression
   slope for future INDPRO growth before PCA. For `pca_lasso`, use equal weights.
2. Score the common component of each original series by its absolute correlation with future
   growth times the fraction of its standard deviation explained by the factors.
   Remove the intercept and factor projections from the candidates and future target.
   The absolute standardized LASSO coefficients give the residual scores.
3. Tune the penalty by squared error across three expanding folds within training. Each fold
   refits the standardization, slopes, factors and residual regressions using only the prefix
   and observed labels. The input panel already has the pipeline's training-period cleaning.
   Refit at the training cutoff. The default `scoring_horizons: [1]` matches the forecast.
   Using `[1, 2, 3]` averages selection scores across the earlier study's horizons.
4. By default, reserve five slots each for high common scores, nonzero residual scores and
   strong scores on both measures. Rank the last group by the lower of the two percentile
   ranks. Fill unused slots from the common ranking. The size is the sum of `common_k`,
   `idiosyncratic_k` and `both_k`. Keep the controls' top-k setting aligned with this sum.
5. With a cap, try the joint and residual picks in descending residual score order, then
   scan the common ranking. Skip a series if its absolute training correlation with any
   accepted series exceeds the cap. PCA raises an error if it cannot fill the requested
   size. The random control filters the same permutation as `random_k` before the pipeline
   takes its first 15 entries. The pipeline skips a draw if its ranking is too short.

## Checks on the pinned data

Each row covers 105 pairs among 15 auxiliaries. All 20 capped random draws also supplied
at least 15 eligible series. These checks measure redundancy before model training.

| Selection | Mean absolute correlation | Maximum absolute correlation |
|---|---:|---:|
| Ordinary PCA, one factor, uncapped | 0.2884 | 0.9811 |
| Ordinary PCA, five factors, capped | 0.1770 | 0.3964 |
| Scaled PCA, five factors, capped | 0.1826 | 0.3962 |

Under `runs/<experiment>/selection/INDPRO/<selector>/`, inspect `selection.csv`,
`artifacts/candidate_scores.csv` for the PCA methods, and `diagnostics.json` for
exclusions, fold dates, penalties and rejected pairs. For a ranking, the diagnostics
describe the entire ranking. Each training run records its actual subset in `selected_series.csv`.

As a separate reproduction check, the September 2026 panel from the earlier PatchTST
study (1980–2019 training data, 124 candidates, three scoring horizons) yielded the
same eight sets of series for ordinary and scaled PCA, one and five factors, with and
without the cap. The original forecast errors belong to that study's data split and model.
