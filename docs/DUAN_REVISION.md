# Table 6 · log-L2 smearing correction

The original results are preserved at commit `686c0b235fd6ca01c52ddc1187778bec4b98ffc4`. This correction is identified as `jtaer-4555309-minor-v1`. It concerns the log-L2 comparison only. No customer records or individual predictions are included in the added outputs.

## Reproduce the comparison

Use the repository environment from the README. The paired check was run on Python 3.12.16, LightGBM 4.6.0, scikit-learn 1.8.0, NumPy 2.3.5, and pandas 2.2.3. The code limits native threads to one per worker. From the repository root run

```bash
python src/check_duan_revision.py --workers 4
python src/sync_duan_results.py
python src/jtaer_r2_dec28_audit.py
```

The first command regenerates three aggregate CSVs in `results/duan_revision/`. It fits the occurrence model and the log-L2 model directly from the public panel. It uses the same customer splits, inner folds and isotonic fit as the G20_V0_iso factorial pipeline. The second command checks the 03b tables and the stage_3 block of the master JSON. The third runs the existing selected manuscript checks and split audit. The full pipeline remains available via the README and requires the prediction parquet files described there.

To reconstruct the updated 03b CSVs and JSON from scratch, start in a separate copy containing the revised scripts and the three original result files from commit 686c0b2. Run the paired check, then `python src/sync_duan_results.py --apply` once. This option writes both 03b files and the stage_3 summary after checking the old log-L2 rows. Omit --apply to verify an already corrected checkout.

## Estimator and outputs

With f the clipped prediction of log(1 + Y), S is the mean of exp(clip(log(1 + Y) - f, -10, 10)) among held-out positive training observations. The previous positive-balance estimate was max(S × expm1(f), 0). The revision applies max(S × exp(f) − 1, 0) via the helper shared by Stage 3 and the paired check. Both use the same estimated occurrence probabilities, residual clipping, S, and queue tie-breaking. This is a clipped-residual implementation. A common factor for conditional means relies on the exponential residual moment being constant across predictors.

- `paired_cells.csv` gives the original and corrected metrics for each of 39 splits. The split manifest is checked during fitting.
- `table6_comparison.csv` reports the mean over 36 cells, steps 1–12 (February 2020 through January 2021) and seeds 42, 52 and 62. The difference is corrected minus original. At display precision only Type A MAE changes, from KRW 2,822,103 to KRW 2,822,104.
- `queue_changes.csv` counts entrants to the 5% and 10% lists and changes in selection status at the two absolute thresholds. All counts are zero across 39 splits. Thresholds are expressed in KRW. The 36 common cells include 1,326,192 customer-month evaluations across seeds.

## Diagnostic column in the 03b files

The historical log-L2 a_aw_auc values in 03b reproduce when Type A amount-weighted AUC ranks the product score. The current public evaluator and Section 4.5 rank occurrence probabilities for two-part models. The paired file consistently uses the latter definition for both versions. To compare to the old CSV, use diagnostic_score_aw_auc_original in queue_changes.csv. It matches all 39 archived log-L2 cells. The refreshed 03b files use the shared isotonic probabilities for the two-part LightGBM rows and historical positive frequencies for HistMean. The one-stage model uses predicted amounts. This auxiliary column does not appear in Table 6. The diagnostic alignment is separate from the change to the severity formula.
