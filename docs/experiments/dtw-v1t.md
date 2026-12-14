# DTW experiment v1t: DTW on the transformed view (2026-12-14)

A follow-up to the frozen [dtw-v1.md](dtw-v1.md), with exactly one design change. It is the "`view: transformed` (cycles instead of trends)" robustness check from v1's parking lot. Config: `configs/experiments/dtw_v1t_q2_indpro.yaml`.

This note was written after the v1 test results had been viewed and before any v1t run.

## What changes

| # | Parameter | v1 | v1t |
|---|---|---|---|
| D1 | `dtw.view` | `levels` | **`transformed`** |

Every other design row is **unchanged from dtw-v1.md**:
- **A. Scope:** A1–A4.
- **B. Data and splits:** B1, B2, B3–B5, B6, B7, B8.
- **C. Cleaning:** C1, C2, C3, C4–C5. C1's clause "DTW uses uncleaned levels" no longer applies, because D1 changes what DTW reads. The cleaning itself is unchanged.
- **D. DTW:** D2, D3 (`fw_mode: diff`), D4, D5, D7, D8, D9.
- **E. Q1 analysis:** E1–E3, E5–E7.
- **F. Q2 analysis:** F1, F2, F4–F7.
- **G. Model and training:** G1, G3–G11. G10 keeps its 2026-12-14 clarification: early stopping on validation MSE (`training.stop_metric: mse`, see DECISIONS.md).
- **H. Evaluation:** H1–H8.

## Why

- **Q1:** in v1, DTW on levels mostly grouped series by trend shape. For example, nominal series matched price indexes.
- **Q2:** correlation on the transformed view did better than DTW in v1.
- **The mismatch:** the model trains on the transformed data, so v1 chose series in one space and trained in another.
- **The question:** v1t tests whether DTW computed in the same space as the model does better.

## What the transformed view is

This is `Panel.transformed` (`src/fredpipe/data/panel.py`, `src/fredpipe/data/clean.py`):
1. **tcodes:** the FRED-MD tcodes are applied on the full vintage history, so the panel start loses no months. The result is then cut to 1960-01..2024-12.
2. **Outliers (`iqr10`):** a value more than 10 IQR from the training median becomes missing.
3. **Forward fill:** missing values, including removed outliers, are filled with the last earlier value, never backwards.
4. **Leading gaps:** gaps at the start of training (late-starting series) are filled with that series' training median, a constant stretch.

DTW reads training months only (1960-01..1999-12), as in v1. With `fw_mode: diff`, each series is z-normalised and compared on plain differences and deviations, so negative and zero values are fine.

## Predictions (recorded before the run; these are predictions, not results)

1. **k ≤ 3:** about the same RMSE as v1, because the same industrial-production sub-indexes should stay at the top of the ranking.
2. **k ≈ 5–20:** the DTW curve moves toward the correlation curve and may beat AR.
3. **Large k:** the v1 hump at k = 60 shrinks.
4. **Q1:** group alignment drops for the groups that v1 grouped by trend, such as Prices and the nominal series. Real-activity series cluster more tightly with INDPRO.
5. **Overlap with correlation:** the top-k overlap of DTW-transformed with correlation is higher than that of DTW-levels with correlation. In v1 the levels overlap was 4 of 5, 5 of 10 and 10 of 20.

## How v1t is analysed

- **Within v1t, the pre-registered rules apply unchanged:** the Q2 cutoff rules (F4), the DM families with Holm correction (H5–H7), and the Q1 statistics (E2–E7).
- **The comparison with v1 is exploratory:** `scripts/dtw_view_comparison.py` gives ranking overlaps, RMSE curves side by side and the F4 quantities. It produces tables and plots only, with no new tests and no new significance claims.
- **Sanity check:** v1t re-runs every non-DTW selector. Their test RMSEs should match v1 for the same seed and k.
