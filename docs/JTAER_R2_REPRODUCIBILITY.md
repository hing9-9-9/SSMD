# JTAER-4555309 Round-2 Reproducibility & Audit Supplement

## Minor revision · jtaer-4555309-minor-v1

The baseline is [686c0b2](https://github.com/hing9-9-9/SSMD/tree/686c0b235fd6ca01c52ddc1187778bec4b98ffc4). The [paired audit](DUAN_REVISION.md) documents the corrected log-L2 smearing comparison in Table 6. It can run from the public panel without saved predictions. For Table A6, filter `results/jtaer_r2/03_monetary_calibration_disaggregated.csv` by model and by `axis` (month or decile). The `stratum` column identifies the 13 months or D1 through D10.


This document maps the Round-2 revision analyses (December 2026) to executable commands, software versions, random seeds, feature definitions, and output tables under `results/` and `results/jtaer_r2/`. Both `data/card_transaction_SSMD.csv` (184,190 customers × 36 columns) and `data/splits/seed_target_month_splits.csv` (39 outer splits) are tracked directly in the public repository under institutional public-release authorization.

All primary CSVs under `results/` (`ablation/`, `decision_support/`, `factorial/`, `internal/`) have been regenerated under the unified deterministic queue tie-break rule (`metrics.monitoring_topk_indices`: descending score, ascending `orig_idx`) for the manuscript tables. Pre-unification Round-1 CSVs are archived under `results/legacy/` strictly as historical baselines for automated comparison.

## Software Environment & Seeds
- **Runtime**: Primary runs on Python `3.13.11`, LightGBM `4.6.0`, scikit-learn `1.8.0`, NumPy `2.3.5`, pandas `2.3.3`, statsmodels, pyarrow, scipy, matplotlib; public aggregation and synthetic verification additionally confirmed compatible on Python `3.12.16` and pandas `2.2.3` (with LightGBM `4.6.0`, scikit-learn `1.8.0`, NumPy `2.3.5`).
- **Outer split seeds**: `42, 52, 62` across 13 monthly target horizons (`202001`–`202101`, verified byte-for-byte against `data/splits/seed_target_month_splits.csv`).
- **Bootstrap seeds**: Moving-block bootstrap seed `20261224` (`B = 5,000`, contiguous block lengths `L = 2, 3, 4`); multinomial customer-cluster bootstrap seed `20261225` (`B = 500`, `Multinomial(184190, 1/184190)` weights held fixed across all months, seeds, and models).
- **LightGBM baseline hyperparameters** (Section 4.2): `learning_rate = 0.05`, `max_depth = 5`, `num_leaves = 31`, `n_estimators = 200`, occurrence early-stopping patience `20` (80/20 inner split monitoring validation mean focal loss `focal_eval`), baseline focal occurrence training via **focal-style gradient reweighting** `g_current = (p - y) * (1 - q)^gamma` (`exact_gradient=False`, default) with positive Hessian approximation `h_proxy = max(p * (1 - p), 1e-6)` and unweighted custom focal gradients (normalized inverse-class / Type-frequency weights apply to built-in BCE occurrence heads and to `G1`/`G2` positive-amount severity heads); exact first-derivative sensitivity via **exact focal gradient with the same Hessian approximation** (`exact_gradient=True`, `g_exact = (p - y) * (1 - q)^(gamma - 1) * [(1 - q) - gamma * q * log(q)]`, same `h_proxy`); Huber severity `alpha = 0.9` (LightGBM 4.6.0 default Huber transition threshold, explicitly set in the Huber branch) on `log1p(Y)` clipped to `[0, q_{0.995}(log1p(Y)) + 0.5]`; direct two-part Tweedie severity `variance_power = 1.5` (LightGBM built-in log link fitted directly on untransformed positive balances `Y > 0`).

## Prerequisite & Executable Commands (Fresh Clone)

> **Prerequisite:** Because customer-level `.parquet` prediction files are git-ignored by design, running the Round-2 scripts from a fresh clone requires generating `results/internal/predictions/` (`>= 429` files) and `results/factorial/predictions/` (`1,053` files) first via Steps 3–4 in `README.md` (`experiments.py --task model/baselines/factorial`). The fast synthetic smoke test (`synthetic_demo.py`), split verification (`jtaer_r2_dec28_audit.py --splits-only`), and dynamic CSV-to-manuscript audit (`jtaer_r2_dec28_audit.py`) run immediately on a fresh clone without `.parquet` files.

```bash
# 0. Fast standalone synthetic smoke test (<10s) & 39/39 split provenance check
python src/synthetic_demo.py --out results/jtaer_r2/synthetic_demo
python src/jtaer_r2_dec28_audit.py --splits-only

# (Prerequisite on fresh clone: run Steps 3–5 in README.md to populate results/*/predictions/*.parquet)

# 1. Full 8-stage Round-2 empirical audit and revision experiments
python src/jtaer_r2_revision_experiments.py --stage all

# 2. Three-seed strict chronological expanding-window benchmark (201901..t-1 summaries, out-of-time lag_iso)
python src/jtaer_r2_stage6b_expanding_summary.py

# 3. Chronological external-flag paired comparison (Table 9 + Table A13), 39-split F1 reconciliation (Table A11), and Tweedie log-link check
python src/jtaer_r2_prof_kim_followup.py

# 4. Huber alpha=0.9 raw-data audit, 30-combo focal derivative verification, and 13m + 7m exact-focal-gradient comparison (Table A14)
python src/jtaer_r2_focal_huber_audit.py

# 5. Dynamic CSV-to-manuscript tie-break audit (10a), LOMO & 5%->10% slice sensitivity (10b), and 39/39 split-hash verification (10c)
python src/jtaer_r2_dec28_audit.py
```

## 36-Column Panel Feature Dictionary (`data/card_transaction_SSMD.csv`)
| Columns (count) | Role in Pipeline | Description / Table A1 Correspondence |
|---|---|---|
| `account_id`, `member_id` (2) | Identifiers (excluded from modeling) | Synthetic deterministic review-package IDs (row-order based; not raw hashes). |
| `age_band`, `sex_code` (2) | Metadata (excluded from predictive models) | Coarse demographic codes retained only in panel schema; never used as model inputs. |
| `delinq_201901` .. `delinq_201912` (12) | History window (`201901`–`201912`) | Monthly internal on-book delinquency balance stocks (KRW) defining internal taxonomy status and pre-target predictors. |
| `delinq_202001` .. `delinq_202101` (13) | Evaluation targets & lagged predictors | Target month `t` balance `Y_t` (0-inflated stock) and strictly pre-target lagged internal balances `201901..(t-1)`. |
| `cb_flag_1` .. `cb_flag_7` (7) | Static external snapshot (`201912` cutoff, `202001` extract) | Generalized names for the seven external adverse-signal fields in **Table A1** (`kfb_nice`, `kfb_1y`, `nice_1y`, `nice_30`, `nice_60`, `nice_90`, `nice_day`); externally flagged if any field `> 0`. |

## Final Manuscript Table-to-Artifact Mapping (`main.pdf` & `main_clean.pdf`, 39 pp.)
- **Table 1** (p. 8), **Table A1** (p. 28, Appendix A.1 field definitions for `cb_flag_1`..`cb_flag_7`), & **Table A2** (p. 29, Appendix A.1): `results/data_profile/summary.csv`, `results/jtaer_r2/01b_leakage_audit_13m.csv`, `results/jtaer_r2/01_leakage_and_jan_exclusion.csv` (13-month temporal-alignment/split-disjointness audit & `202002–202101` Jan-exclusion sensitivity).
- **Table 2** (p. 10) & **Table 10** (p. 24): Conceptual synthesis tables (risk-intelligence objects and empirical-to-governance synthesis; no standalone CSV artifact).
- **Table 3** (p. 12) & **Table 5** (p. 17): `results/internal/summary.csv`, `results/factorial/summary.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv` (overall & Type A rare-event AP alongside `HistMean` benchmark row).
- **Table 4** (p. 16) & **Table A7** (p. 32, Appendix A.5): `results/decision_support/summary.csv` (standardized to `KRW M`).
- **Table 6** (p. 18, Section 5.3): `results/jtaer_r2/03b_severity_alternatives.csv` & `03b_severity_alternatives_detail.csv` (common 12-month `202002–202101` & 13-month comparison of log-Huber, past-only `Lag1Scale` $a_t$, `ExpScale`, two-part direct `TweedieSev` [built-in log link on untransformed $Y>0$], log-L2 `Duan` smearing, one-stage `Tweedie`, and `HistMean`).
- **Table 7** (p. 20, Section 5.4): `results/factorial/summary.csv`, `results/jtaer_r2/01_leakage_and_jan_exclusion.csv`, `results/jtaer_r2/02_rare_event_ap_and_f1.csv`.
- **Table 8** (p. 20, Section 5.5): `results/type_a_gap/summary.csv`.
- **Table 9** (p. 21, Section 5.6 — promoted main-text chronological benchmark): `results/jtaer_r2/06c_chronological_expanding_summary.csv`, `06d_chronological_expanding_monthly.csv`, & `06e_chronological_flg_summary.csv` (3 seeds × 7 origins, expanding-history summaries, strict out-of-time `lag_iso`, `TP_F20_Flg` [+7 external fields], `LagScale`, `TweedieSev`, and `202002_noJan` invariance); trailing-12m truncation sensitivity in `06_chronological_rolling_validation.csv`.
- **Table A3** (p. 29, Appendix A.2): `results/jtaer_r2/07b_table_a2_clustered.csv` (customer-clustered SEs across 16,751 / 9,723 customer clusters) & `07c_g0_external_matched.csv` (matched unweighted `G0` internal-only vs. external-flag check).
- **Table A4** (p. 30, Appendix A.3): `results/jtaer_r2/07_dependence_inference.csv` (win-month counts `/13`, LOMO ranges, moving-block bootstrap `L=2,3,4`, and multinomial customer-cluster bootstrap across all 20 core + 4 external-flag contrasts).
- **Table A5** & **Table A6** (p. 31, Appendix A.4): `results/decision_support/summary.csv` & `results/jtaer_r2/03_monetary_calibration_disaggregated.csv` (`KRW 65.32K` sensitivity row & disaggregated ratios by month, Types A–D, and deciles D1–D10).
- **Table A8** (p. 32, Appendix A.6): `results/decision_support/summary.csv` (`rolling_origin_temporal_validation`; unified `monitoring_topk_indices`: `TP_F20_G0` Capture@10 `91.33%`, `TP_F20_G2` Capture@10 `91.03%`).
- **Table A9** (p. 33, Appendix A.6): `results/jtaer_r2/04_subperiod_drift_6v7.csv` & `04b_subperiod_panel_stats.csv` (Early 6m `202001–202006` vs. Late 7m `202007–202101` distribution shift).
- **Table A10** (p. 33, Appendix A.7): `results/ablation/summary.csv` (`ablation_summary`; unified `monitoring_topk_indices`: `TP_BCE_G0` `85.66%`, `TP_F20_G0` `86.05%`, `Tweedie` `85.70%`) & `results/jtaer_r2/02_rare_event_ap_and_f1.csv` / `03b_severity_alternatives.csv`.
- **Table A11** (p. 33, Appendix A.8): `results/internal/summary.csv`, `results/jtaer_r2/02b_table_a8_f1.csv`, & `results/jtaer_r2/02c_f1_protocol_reconciliation.csv` (complete overall & Type A validation-selected F1 under the identical nested out-of-fold protocol for `TP_F20_G0`, `TP_F20_G1`, and `TP_F20_G2`).
- **Table A12** (p. 34, Appendix A.9): `results/jtaer_r2/08_hyperparam_depth_sensitivity.csv` (Panel A: depths `4/15`, `5/31`, `6/63`) & `05_disjoint_es_cal_3way.csv` (Panel B: customer-disjoint `60/10/10` vs. shared `64/16` inner split).
- **Table A13** (p. 35, Appendix A.10): `results/jtaer_r2/06f_chronological_flg_monthly_paired.csv` & `06g_chronological_flg_cell_detail.csv` (7-month paired `TP_F20_Flg − TP_F20_G1` chronological differences under `none` and `lag_iso`, plus 9-column external-encoding check).
- **Table A14** (p. 36, Appendix A.11): `results/jtaer_r2/09a_huber_alpha_verification.csv` (Huber `alpha = 0.9` raw-data verification), `09b_focal_gradient_verification.csv` (30-combination central finite-difference verification), `09c/09d/09e_contemp13m_focal_grad_*.csv` (13-month 39-split exact-focal-gradient comparison), `09f/09g/09h/09i_chrono7m_*.csv` (7-month chronological `TP_F20_G1` vs. `TP_F20_Flg` exact-focal-gradient comparison), & `10b_chrono7m_lomo_and_slice_summary.csv` (leave-one-month-out sensitivity & 5%→10% marginal capture summary).
- **Automated Dynamic Queue Tie-Break & Split-Provenance Audits**: `results/jtaer_r2/10a_manuscript_tie_break_audit.csv` dynamically reads every recalculated primary CSV under `results/` (no hardcoded post-fix results), diffs against `results/legacy/` where applicable, and asserts `223/223` automated matches against the final manuscript across Tables 4, 6, 7, 9, A7, A8, A9, A10, A12 Panel A, and A14 (plus exact `< 1e-12` cell-level parity across 468 `decision_support` cells and 312 `internal` cells vs. `09c`); `results/jtaer_r2/10c_split_provenance_verification.csv` verifies 39/39 exact SHA-256 hash reproduction of `data/splits/seed_target_month_splits.csv` from `data/card_transaction_SSMD.csv` via `data.build_shared_split_map`.
