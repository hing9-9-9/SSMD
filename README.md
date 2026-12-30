# SSMD Review Package (`jtaer-4555309`)

## Minor revision · jtaer-4555309-minor-v1

The baseline is [686c0b2](https://github.com/hing9-9-9/SSMD/tree/686c0b235fd6ca01c52ddc1187778bec4b98ffc4). The [paired audit](docs/DUAN_REVISION.md) documents the corrected log-L2 smearing comparison in Table 6. It can run from the public panel without saved predictions. For Table A6, filter `results/jtaer_r2/03_monetary_calibration_disaggregated.csv` by model and by `axis` (month or decile). The `stratum` column identifies the 13 months or D1 through D10.


This repository contains the complete de-identified 184,190-customer analysis-ready panel (`data/card_transaction_SSMD.csv`, publicly released under institutional authorization), the 39-split provenance manifest (`data/splits/seed_target_month_splits.csv`), all SSMD source code and Round-2 audit scripts (`src/`), a fast standalone synthetic smoke test (`src/synthetic_demo.py`), reported figures (`results/figures/`), and aggregate/cell-level CSV outputs (`results/`) for the manuscript.

All fixed-capacity queue and top-$k$ capture metrics across both the primary pipeline and Round-2 scripts use the unified deterministic selector `metrics.monitoring_topk_indices` (descending predicted score, ascending original customer index `orig_idx` tie-break). Pre-unification Round-1 CSV outputs are preserved under `results/legacy/` strictly for historical comparison; all default paths under `results/` match the final manuscript.

## Repository Layout

- `data/card_transaction_SSMD.csv`: de-identified 184,190-customer, 36-column analysis-ready panel (synthetic row-order `account_id`/`member_id`, generalized `cb_flag_1`..`cb_flag_7`; raw institutional identifiers excluded; see `docs/DATASET.md`).
- `data/splits/seed_target_month_splits.csv`: 39 seed–target-month split provenance manifest (`train_index_hash` / `test_index_hash` deterministically reproduced 39/39 by `data.build_shared_split_map` and verified in `results/jtaer_r2/10c_split_provenance_verification.csv`).
- `src/`: source code for data profiling, core/baseline/factorial experiments, ablations, Type A gap analysis, decision-support analyses, figure generation, standalone synthetic smoke test (`src/synthetic_demo.py`), and Round-2 revision audits (`src/jtaer_r2_*.py`).
- `results/`: primary tracked aggregate/cell-level CSVs and figures matching the final manuscript (`data_profile/`, `internal/`, `factorial/`, `ablation/`, `type_a_gap/`, `decision_support/`, `figures/`, `jtaer_r2/`).
- `results/legacy/`: archived pre-tie-break-unification CSVs retained solely as historical baselines for automated diffing (`results/legacy/README.md`). Excluded from active pipeline reads.
- `docs/DATASET.md`: dataset schema and de-identification notes.
- `docs/REPRODUCIBILITY_MAP.md`: baseline result families, paper naming convention, and output mapping.
- `docs/JTAER_R2_REPRODUCIBILITY.md`: Round-2 software versions, random seeds, Huber `alpha = 0.9` / focal gradient mode options, 36-column feature dictionary, and detailed Round-2 artifact mapping.

**Excluded by design (not tracked in Git):** raw institutional extracts and raw identifiers, runtime caches, build logs, and regenerable customer-level prediction `.parquet` files (`results/internal/predictions/` and `results/factorial/predictions/`, ignored in `.gitignore`).

---

## Fresh-Clone End-to-End Reproduction Sequence (Steps 1–7)

> **Important dependency note:** Customer-level prediction `.parquet` files are intentionally excluded from Git. Downstream scripts (`src/type_a_gap.py`, `src/decision_support.py`, `src/jtaer_r2_revision_experiments.py`, and `src/jtaer_r2_focal_huber_audit.py`) load these locally generated `.parquet` files via `load_saved_parquet()`. When reproducing from a **fresh clone**, execute Steps 1 through 6 in order so that Steps 3–4 populate `results/internal/predictions/` and `results/factorial/predictions/` before Step 5 and Step 6 run.
>
> To audit the already-tracked primary CSVs immediately after cloning (without re-training models), you may run Step 1, Step 2, and `python src/jtaer_r2_dec28_audit.py` directly.

Run all commands below from the repository root.

### 1. Environment & Package Installation

Tested on Python `3.13.11` with LightGBM `4.6.0`, scikit-learn `1.8.0`, NumPy `2.3.5`, pandas `2.3.3`, pyarrow, scipy, statsmodels, and matplotlib (also verified on Python `3.12.16` / pandas `2.2.3`).

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Optional fast (<10s) standalone synthetic smoke test verifying the full taxonomy, two-part/Tweedie training, isotonic calibration, past-only scaling, and replacement-list audit without touching tracked `results/` CSVs:

```bash
python src/synthetic_demo.py --out results/jtaer_r2/synthetic_demo
```

- **Generated files (optional smoke test):** `results/jtaer_r2/synthetic_demo/synthetic_taxonomy.csv`, `results/jtaer_r2/synthetic_demo/synthetic_audit_summary.csv`

### 2. Public Data Loading & 39-Split Provenance Verification

Verify that `data/card_transaction_SSMD.csv` loads cleanly and deterministically reproduces all 39 outer train/test split hashes recorded in `data/splits/seed_target_month_splits.csv`:

```bash
python src/data_profile.py
python src/jtaer_r2_dec28_audit.py --splits-only
```

- **Generated files:**
  - `results/data_profile/summary.csv`
  - `results/figures/monthly_target_profile.png`
  - `results/jtaer_r2/10c_split_provenance_verification.csv` (asserts `39/39` exact SHA-256 index-hash matches)

### 3. Core Model, Baseline, Ablation, and Type A Gap Experiments

Train all core internal two-part configurations, challenger baselines (`HistMean`, `Lasso`, `PrevMonth_persistence`), the two-part vs. one-stage `Tweedie` ablation, and the Type A amount-bin heterogeneity analysis across seeds `42, 52, 62` and all 13 target months (`202001`–`202101`):

```bash
python src/experiments.py --task model --seeds 42,52,62 --replace-existing
python src/experiments.py --task baselines --seeds 42,52,62
python src/ablation.py --seeds 42,52,62
python src/type_a_gap.py --n-bootstrap 2000
```

- **Generated tracked-format CSVs:**
  - `results/internal/summary.csv`, `results/internal/detail.csv`, `results/internal/dataset_checks.json`
  - `results/ablation/summary.csv`, `results/ablation/detail.csv`
  - `results/type_a_gap/summary.csv`, `results/type_a_gap/detail.csv`
- **Generated local prediction `.parquet` files (git-ignored):**
  - `results/internal/predictions/seed_<seed>_step_<step:02d>_<config_id>.parquet` (`429` files = 11 default configs [8 model + 3 baseline] × 39 splits)

### 4. Factorial Calibration & Predictor-Enrichment Experiments

Train the 27-cell factorial bundle (focal `gamma` × predictor enrichment `V0/V1/V2/V3` × calibration `none/iso/platt`, plus `BCE_V0_{none,iso,platt}`):

```bash
python src/experiments.py --task factorial --seeds 42,52,62 --replace-existing
```

- **Generated tracked-format CSVs:**
  - `results/factorial/summary.csv`, `results/factorial/detail.csv`
  - `results/factorial/significance_blocks.csv`, `results/factorial/interaction_tests.csv`
- **Generated local prediction `.parquet` files (git-ignored):**
  - `results/factorial/predictions/<config_id>/seed_<seed>_step_<step:02d>.parquet` (`1,053` files = 27 configs × 39 splits)

### 5. Verify Generated Prediction `.parquet` Files, Then Run Decision-Support & Figures

Confirm that all required customer-level `.parquet` files exist locally before invoking downstream analyses:

```bash
python -c "from pathlib import Path; n_int = len(list(Path('results/internal/predictions').glob('*.parquet'))); n_fac = len(list(Path('results/factorial/predictions').glob('*/*.parquet'))); print(f'internal={n_int} (expected >=429), factorial={n_fac} (expected 1053)'); assert n_int >= 429 and n_fac == 1053"
```

Then run the decision-support suite and regenerate all publication figures:

```bash
python src/decision_support.py
python src/figures.py
```

- **Generated files:**
  - `results/decision_support/summary.csv`, `results/decision_support/detail.csv`
  - `results/figures/baseline_frontier.pdf`
  - `results/figures/two_part_one_stage_tradeoff.png`
  - `results/figures/type_a_gap.png`

### 6. Round-2 Revision Experiments & Automated Verification (Strict Dependency Order)

Execute the five Round-2 scripts in order (later scripts consume summary CSVs produced by earlier stages):

```bash
# 6a. 8-stage Round-2 revision suite (leakage, AP/F1, severity alternatives, drift, 3-way split, rolling, dependence CIs, depth sensitivity)
python src/jtaer_r2_revision_experiments.py --stage all

# 6b. 3-seed strict chronological expanding-window benchmark (Table 9 base rows)
python src/jtaer_r2_stage6b_expanding_summary.py

# 6c. Chronological external-flag paired comparison (Table 9 + Table A13), 39-split F1 reconciliation (Table A11), Tweedie log-link check
python src/jtaer_r2_prof_kim_followup.py

# 6d. Huber alpha=0.9 raw-data verification, 30-combo focal derivative check, 13m + 7m exact-focal-gradient comparison (Table A14)
python src/jtaer_r2_focal_huber_audit.py

# 6e. Dynamic CSV-to-manuscript tie-break parity audit, LOMO & 5%->10% slice summary, and 39/39 split-hash check
python src/jtaer_r2_dec28_audit.py
```

- **Generated files under `results/jtaer_r2/`:**
  - From 6a: `01_leakage_and_jan_exclusion.csv`, `01b_leakage_audit_13m.csv`, `02_rare_event_ap_and_f1.csv`, `02b_table_a8_f1.csv`, `03_monetary_calibration_disaggregated.csv`, `03b_severity_alternatives.csv`, `03b_severity_alternatives_detail.csv`, `04_subperiod_drift_6v7.csv`, `04b_subperiod_panel_stats.csv`, `05_disjoint_es_cal_3way.csv`, `06_chronological_rolling_validation.csv`, `06b_chronological_monthly.csv`, `07_dependence_inference.csv`, `07b_table_a2_clustered.csv`, `07c_g0_external_matched.csv`, `08_hyperparam_depth_sensitivity.csv`, `r2_master_summary.json`
  - From 6b: `06c_chronological_expanding_summary.csv`, `06d_chronological_expanding_monthly.csv`
  - From 6c: `02b_table_a8_f1.csv`, `02c_f1_protocol_reconciliation.csv`, `06e_chronological_flg_summary.csv`, `06f_chronological_flg_monthly_paired.csv`, `06g_chronological_flg_cell_detail.csv` (Tweedie log-link verification runs as an in-process assertion)
  - From 6d: `09a_huber_alpha_verification.csv`, `09b_focal_gradient_verification.csv`, `09c_contemp13m_focal_grad_cells.csv`, `09d_contemp13m_focal_grad_summary.csv`, `09e_contemp13m_focal_grad_monthly_paired.csv`, `09f_chrono7m_focal_grad_summary.csv`, `09g_chrono7m_within_model_monthly.csv`, `09h_chrono7m_flg_minus_g1_monthly.csv`, `09i_chrono7m_focal_grad_cells.csv` (and updates `r2_master_summary.json`)
  - From 6e: `10a_manuscript_tie_break_audit.csv` (dynamically reads primary CSVs under `results/`, diffs against `results/legacy/`, and asserts exact parity with manuscript tables), `10b_chrono7m_lomo_and_slice_summary.csv`, `10c_split_provenance_verification.csv`

### 7. Final Manuscript Table-by-Table & Figure Mapping

All primary CSVs below are unified to the final manuscript's deterministic tie-break rule (`metrics.monitoring_topk_indices`); pre-unification CSVs are archived in `results/legacy/`.

| Manuscript Element | Primary Tracked Artifact(s) | Generating Script(s) |
|---|---|---|
| **Table 1** (p. 8) | `results/data_profile/summary.csv` | `src/data_profile.py` |
| **Table 2** (p. 10), **Table 10** (p. 24) | Conceptual synthesis tables (no standalone CSV) | — |
| **Table 3** (p. 12) | `results/internal/summary.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv` | `src/experiments.py` (`model`, `baselines`), `src/jtaer_r2_revision_experiments.py` |
| **Table 4** (p. 16) | `results/decision_support/summary.csv` (`budgeted_monitoring_value`) | `src/decision_support.py` |
| **Table 5** (p. 17) | `results/factorial/summary.csv`, `results/internal/summary.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv` | `src/experiments.py` (`factorial`, `baselines`), `src/jtaer_r2_revision_experiments.py` |
| **Table 6** (p. 18) | `results/jtaer_r2/03b_severity_alternatives.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table 7** (p. 20) | `results/factorial/summary.csv`, `results/jtaer_r2/01_leakage_and_jan_exclusion.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv` | `src/experiments.py` (`factorial`), `src/jtaer_r2_revision_experiments.py` |
| **Table 8** (p. 20) | `results/type_a_gap/summary.csv` | `src/type_a_gap.py` |
| **Table 9** (p. 21) | `results/jtaer_r2/06c_chronological_expanding_summary.csv`, `results/jtaer_r2/06e_chronological_flg_summary.csv` | `src/jtaer_r2_stage6b_expanding_summary.py`, `src/jtaer_r2_prof_kim_followup.py` |
| **Table A1** (p. 28), **Table A2** (p. 29) | `results/jtaer_r2/01b_leakage_audit_13m.csv`, `results/jtaer_r2/01_leakage_and_jan_exclusion.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table A3** (p. 29) | `results/jtaer_r2/07b_table_a2_clustered.csv`, `results/jtaer_r2/07c_g0_external_matched.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table A4** (p. 30) | `results/jtaer_r2/07_dependence_inference.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table A5**, **Table A6** (p. 31) | `results/decision_support/summary.csv`, `results/jtaer_r2/03_monetary_calibration_disaggregated.csv` | `src/decision_support.py`, `src/jtaer_r2_revision_experiments.py` |
| **Table A7** (p. 32) | `results/decision_support/summary.csv` (`topk_replacement_value`, `topk_replacement_utility_key`) | `src/decision_support.py` |
| **Table A8** (p. 32) | `results/decision_support/summary.csv` (`rolling_origin_temporal_validation`) | `src/decision_support.py` |
| **Table A9** (p. 33) | `results/jtaer_r2/04_subperiod_drift_6v7.csv`, `results/jtaer_r2/04b_subperiod_panel_stats.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table A10** (p. 33) | `results/ablation/summary.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv` | `src/ablation.py`, `src/jtaer_r2_revision_experiments.py` |
| **Table A11** (p. 33) | `results/internal/summary.csv`, `results/jtaer_r2/02b_table_a8_f1.csv`, `results/jtaer_r2/02c_f1_protocol_reconciliation.csv` | `src/experiments.py`, `src/jtaer_r2_revision_experiments.py`, `src/jtaer_r2_prof_kim_followup.py` |
| **Table A12** (p. 34) | `results/jtaer_r2/08_hyperparam_depth_sensitivity.csv`, `results/jtaer_r2/05_disjoint_es_cal_3way.csv` | `src/jtaer_r2_revision_experiments.py` |
| **Table A13** (p. 35) | `results/jtaer_r2/06f_chronological_flg_monthly_paired.csv`, `results/jtaer_r2/06g_chronological_flg_cell_detail.csv` | `src/jtaer_r2_prof_kim_followup.py` |
| **Table A14** (p. 36) | `results/jtaer_r2/09a`..`09i_*.csv`, `results/jtaer_r2/10b_chrono7m_lomo_and_slice_summary.csv` | `src/jtaer_r2_focal_huber_audit.py`, `src/jtaer_r2_dec28_audit.py` |
| **Figures 1–4** | `results/figures/monthly_target_profile.png`, `baseline_frontier.pdf`, `two_part_one_stage_tradeoff.png`, `type_a_gap.png` | `src/data_profile.py`, `src/figures.py` |
| **Automated Parity & Split Audits** | `results/jtaer_r2/10a_manuscript_tie_break_audit.csv`, `results/jtaer_r2/10c_split_provenance_verification.csv` | `src/jtaer_r2_dec28_audit.py` |

## Modeling Options Verified in Code

- **Huber severity parameter:** LightGBM 4.6.0 `alpha = 0.9` is explicitly set inside the Huber branch (matching the raw-data verification in `results/jtaer_r2/09a_huber_alpha_verification.csv`).
- **Focal occurrence gradient modes:** Selectable via `focal_objective(gamma, exact_gradient=False)` (default: `focal-style gradient reweighting`) vs. `exact_gradient=True` (`exact focal gradient with the same Hessian approximation`), verified across 30 combinations against central finite differences in `results/jtaer_r2/09b_focal_gradient_verification.csv`.
- **Queue tie-break rule:** Unified across all primary and Round-2 modules via `metrics.monitoring_topk_indices` (descending score, ascending `orig_idx`), dynamically verified across 223 manuscript-to-CSV assertions in `results/jtaer_r2/10a_manuscript_tie_break_audit.csv`.

See `docs/REPRODUCIBILITY_MAP.md` and `docs/JTAER_R2_REPRODUCIBILITY.md` for full configuration details, paper-to-code model naming, and the 36-column feature dictionary.
