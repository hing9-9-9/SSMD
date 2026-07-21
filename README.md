# SSMD Review Package

This private double-anonymized review repository contains the SSMD source code, the de-identified analysis-ready panel, reported-result figures, and aggregate CSV outputs needed to reproduce the reported experiments.

## Repository Contents

- `src/`: source code for data profiling, model experiments, ablations, decision-support analyses, Type A gap analysis, and figure generation.
- `results/`: tracked aggregate outputs and reported-result figures.
- `docs/DATASET.md`: dataset schema and de-identification notes.
- `docs/REPRODUCIBILITY_MAP.md`: mapping from reported result families to commands and output files.

These two data will be provided upon request.
- `data/card_transaction_SSMD.csv`: de-identified analysis-ready panel.
- `data/splits/seed_target_month_splits.csv`: seed-target-month split provenance.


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
