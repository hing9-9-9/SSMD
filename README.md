# SSMD Review Package

This repository contains the complete de-identified 184,190-customer analysis-ready panel (`data/card_transaction_SSMD.csv`, publicly released under institutional authorization), the 39-split provenance manifest (`data/splits/seed_target_month_splits.csv`), all SSMD source code and Round-2 audit scripts (`src/`), a fast standalone synthetic smoke-test (`src/synthetic_demo.py`), reported-result figures, and cell-level/summary CSV outputs (`results/`) needed to reproduce every table and figure end-to-end from a fresh clone.

## Repository Contents

- `src/`: source code for data profiling, model experiments, ablations, decision-support analyses, Type A gap analysis, figure generation, the standalone synthetic demonstration (`src/synthetic_demo.py`), and Round-2 revision audits (`src/jtaer_r2_revision_experiments.py`, `src/jtaer_r2_stage6b_expanding_summary.py`, `src/jtaer_r2_prof_kim_followup.py`, `src/jtaer_r2_focal_huber_audit.py`, `src/jtaer_r2_dec28_audit.py`).
- `results/`: tracked aggregate outputs, reported-result figures, and Round-2 audit outputs (`results/jtaer_r2/`).
- `docs/DATASET.md`: dataset schema and de-identification notes.
- `docs/REPRODUCIBILITY_MAP.md`: mapping from baseline reported result families to commands and output files.
- `docs/JTAER_R2_REPRODUCIBILITY.md`: Round-2 table-to-artifact mapping (`Tables 1–10`, `Tables A1–A14`), software versions, seeds, Huber `alpha = 0.9` / focal gradient mode options, and 36-column feature dictionary.

Included analysis data and split provenance (publicly distributed with institutional authorization; see `docs/DATASET.md`):
- `data/card_transaction_SSMD.csv`: de-identified 184,190-customer, 36-column analysis-ready panel (synthetic row-order `account_id`/`member_id`, generalized `cb_flag_1`..`cb_flag_7`; raw institutional identifiers excluded).
- `data/splits/seed_target_month_splits.csv`: 39 seed–target-month split provenance manifest (`train_index_hash` / `test_index_hash` deterministically reproduced 39/39 by `data.build_shared_split_map` and verified in `results/jtaer_r2/10c_split_provenance_verification.csv`).

Excluded by design: raw institutional extracts and raw identifiers, external validation code/results, archive files, runtime caches, regenerable intermediate prediction `.parquet` files (recreated locally under `results/internal/predictions/` and `results/factorial/predictions/`), build logs, and unused figures.

## Setup

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Reproduce Outputs

Run commands from the repository root.

```bash
python src/data_profile.py
python src/experiments.py --task all --seeds 42,52,62 --replace-existing
python src/experiments.py --task factorial --seeds 42,52,62
python src/ablation.py --seeds 42,52,62
python src/type_a_gap.py --n-bootstrap 2000
python src/decision_support.py
python src/figures.py
```

Prediction files are regenerated locally under `results/internal/predictions/` and `results/factorial/predictions/` and are intentionally not tracked. The factorial task regenerates the calibration bundle (focal gamma x predictor enrichment x calibration); `decision_support.py` consumes its prediction files for the decision-rule, low-amount Type A coverage, temporal calibration, and lagged-calibrator analyses.

## Reported-Result Artifacts

Included figures:

- `results/figures/monthly_target_profile.png`
- `results/figures/baseline_frontier.pdf`
- `results/figures/two_part_one_stage_tradeoff.png`
- `results/figures/type_a_gap.png`

Included CSV outputs:

- `results/data_profile/summary.csv`
- `results/internal/summary.csv`
- `results/internal/detail.csv`
- `results/decision_support/summary.csv`
- `results/decision_support/detail.csv`
- `results/factorial/summary.csv`
- `results/factorial/detail.csv`
- `results/factorial/significance_blocks.csv`
- `results/factorial/interaction_tests.csv`
- `results/ablation/summary.csv`
- `results/ablation/detail.csv`
- `results/type_a_gap/summary.csv`
- `results/type_a_gap/detail.csv`

## Round-2 Revision Audits & Fast Synthetic Smoke Test

For a quick (<10s) standalone smoke test of the full taxonomy, two-part/Tweedie training, isotonic calibration, past-only scaling, and replacement-list audit workflow on synthetic data, run:

```bash
python src/synthetic_demo.py --out results/jtaer_r2/synthetic_demo
```

Using the included `data/card_transaction_SSMD.csv` and `data/splits/seed_target_month_splits.csv`, the Round-2 audit suite reproduces all Round-2 tables under `results/jtaer_r2/` directly from a fresh clone without modifying any original tracked CSVs in `results/`:

```bash
python src/jtaer_r2_revision_experiments.py --stage all
python src/jtaer_r2_stage6b_expanding_summary.py
python src/jtaer_r2_prof_kim_followup.py
python src/jtaer_r2_focal_huber_audit.py
python src/jtaer_r2_dec28_audit.py
```

Both occurrence focal gradient modes are selectable via `focal_objective(gamma, exact_gradient=False)` (default: `focal-style gradient reweighting`) vs. `exact_gradient=True` (`exact focal gradient with the same Hessian approximation`), with LightGBM Huber `alpha = 0.9` explicitly set inside the Huber branch. All fixed-capacity queue tables in the manuscript use `metrics.monitoring_topk_indices` (descending score, ascending original customer index `orig_idx` tie-break), and all 675 month–seed evaluation rows (`09c` + `09i`) are hosted publicly under `results/jtaer_r2/`. See `docs/JTAER_R2_REPRODUCIBILITY.md` for the exact software environment, seeds, 36-column feature dictionary, and complete table-to-artifact mapping (`Tables 1–10`, `Tables A1–A14`).
