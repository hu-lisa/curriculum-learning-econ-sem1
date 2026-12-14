# Standalone INDPRO selection experiments

[Findings and score tables](../../outputs/analysis/indpro_pca_lasso/README.md) · Fardin Ahmed

This directory preserves the exploratory code separately from the shared fredpipe implementation. Run the commands from this directory in a dedicated Python 3.11 virtual environment. The pinned requirements here apply only to these runs.

The historical study used the [September 2026 FRED-MD vintage](https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/2026-09-md.csv) saved locally as `2026-09-md.csv`. Verify SHA-256 `d6e239038afbdbf4667c2a63c13c942817bc196fedab4355cd7e0d353ecdd65d`. The benchmark JSON files contain the original seeds, controls and protocol. The study does not change the team's default data.

## Rebuild in order

The full run retrains over a thousand models. Published summary tables can be read without training. Windows PowerShell example using a fresh environment in this folder.

~~~powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-patchtst.txt
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py measure_redundancy.py
& $py run_redundancy_sweep.py --select-only
& $py test_pool_persistence.py
& $py run_patchtst_suite.py --pairs 20 --workers 2
& $py investigate_relevance.py --workers 2
& $py spca_refit.py --design
foreach ($seed in 0..4) {
    & $py spca_trial.py --seed $seed
    & $py spca_refit.py --seed $seed
}
& $py spca_evaluate.py
& $py spca_history.py
& $py spca_summary.py
& $py transfer_scores.py
& $py transfer_design.py --design
& $py transfer_random.py --design
foreach ($seed in 0..4) {
    & $py transfer_design.py --seed $seed
    & $py transfer_probe.py --seed $seed
    & $py transfer_random.py --seed $seed
}
& $py transfer_summary.py
& $py transfer_checks.py
& $py transfer_mechanism.py
& $py transfer_random.py --evaluate
~~~

Generated run records stay under the local results directory. The analysis scripts check schedules, initial weights, update counts and dates. A different runtime may produce different numerical results. The independent follow-up draws are in the random_check subfolder. Horizon 0 summarizes all three horizons. For error contrasts, negative changes favor the first group. For gain columns, positive values indicate improvements.
