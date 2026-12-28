# SSMD Review Package

This repository contains the SSMD source code, a self-contained runnable synthetic demonstration script (`src/synthetic_demo.py`), reported-result figures, and aggregate CSV outputs needed to reproduce or audit the reported experiments. Restricted institutional panel files are not hosted publicly and are provided only upon reasonable request subject to contractual and privacy restrictions (see below).

## Repository Contents

- `src/`: source code for data profiling, model experiments, ablations, decision-support analyses, Type A gap analysis, figure generation, the standalone synthetic demonstration (`src/synthetic_demo.py`), and Round-2 revision audits (`src/jtaer_r2_revision_experiments.py`, `src/jtaer_r2_stage6b_expanding_summary.py`, `src/jtaer_r2_prof_kim_followup.py`, `src/jtaer_r2_focal_huber_audit.py`, `src/jtaer_r2_dec28_audit.py`).
- `results/`: tracked aggregate outputs, reported-result figures, and Round-2 audit outputs (`results/jtaer_r2/`).
- `docs/DATASET.md`: dataset schema and de-identification notes.
- `docs/REPRODUCIBILITY_MAP.md`: mapping from baseline reported result families to commands and output files.
- `docs/JTAER_R2_REPRODUCIBILITY.md`: Round-2 table-to-artifact mapping (`Tables 1–10`, `Tables A1–A14`), software versions, seeds, Huber `alpha = 0.9` / focal gradient mode options, and 36-column feature dictionary.

These two restricted data files are excluded from the public repository and may be provided by the corresponding author upon reasonable request, subject to institutional and external credit-bureau disclosure restrictions and longitudinal re-identification safeguards (see `docs/DATASET.md`; `results/jtaer_r2/10c_panel_reidentification_risk_summary.csv` reports aggregate uniqueness counts):
- `data/card_transaction_SSMD.csv`: de-identified analysis-ready panel (99.77% of positive-balance customers are `k = 1` unique longitudinal trajectories even after identifier removal, precluding open public redistribution without formal anonymization approval and dual issuer/CB consent).
- `data/splits/seed_target_month_splits.csv`: seed-target-month split provenance (exact 39 outer splits are deterministically defined in code by `data.build_shared_split_map`).


Excluded by design: raw institutional data, external validation code/results, archive files, runtime caches, prediction parquet files, account-level sample exports, build logs, and unused figures.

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

## Round-2 Revision Audits & Synthetic Reproducibility Demo

To verify the full taxonomy, two-part/Tweedie training, isotonic calibration, past-only scaling, and replacement-list audit workflow **without** institutional data, run the standalone synthetic demo:

```bash
python src/synthetic_demo.py --out results/jtaer_r2/synthetic_demo
```

With the restricted panel available locally, the Round-2 audit suite reproduces all Round-2 tables under `results/jtaer_r2/` without modifying any original tracked CSVs in `results/`:

```bash
python src/jtaer_r2_revision_experiments.py --stage all
python src/jtaer_r2_stage6b_expanding_summary.py
python src/jtaer_r2_prof_kim_followup.py
python src/jtaer_r2_focal_huber_audit.py
python src/jtaer_r2_dec28_audit.py
```

Both occurrence focal gradient modes are selectable via `focal_objective(gamma, exact_gradient=False)` (default: `focal-style gradient reweighting`) vs. `exact_gradient=True` (`exact focal gradient with the same Hessian approximation`), with LightGBM Huber `alpha = 0.9` explicitly set inside the Huber branch. All fixed-capacity queue tables in the manuscript use `metrics.monitoring_topk_indices` (descending score, ascending original customer index `orig_idx` tie-break), and all 675 month–seed evaluation rows (`09c` + `09i`) are hosted publicly under `results/jtaer_r2/`. See `docs/JTAER_R2_REPRODUCIBILITY.md` for the exact software environment, seeds, 36-column feature dictionary, and complete table-to-artifact mapping (`Tables 1–10`, `Tables A1–A14`).
