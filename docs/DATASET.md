# Dataset

`data/card_transaction_SSMD.csv` (`184,190` customers × `36` columns) is the de-identified analysis-ready review panel (not the raw institutional extract), and `data/splits/seed_target_month_splits.csv` is the 39-split provenance manifest (`seeds = 42, 52, 62` × `13` evaluation months `202001`–`202101`). Both files are publicly distributed in this repository under institutional public-release authorization, enabling full end-to-end replication of all reported tables and figures directly from a fresh clone. For a fast standalone smoke test, run `python src/synthetic_demo.py`.

## De-Identification

- Raw institutional identifiers are excluded.
- `account_id` and `member_id` are synthetic deterministic review-package IDs generated from row order only; they are not hashes of the raw identifiers.
- External adverse-signal variable names are generalized to `cb_flag_1` through `cb_flag_7`.
- Demographics are retained only as coarse `age_band` and `sex_code` metadata columns in the panel schema; they are never used as predictive model inputs and are not used to make protected-class legal or intervention-outcome claims.

## Columns

- `account_id`: synthetic account-level ID.
- `member_id`: synthetic member-level ID.
- `age_band`: coarse age band code from the analysis extract.
- `sex_code`: coarse sex code from the analysis extract.
- `delinq_201901` ... `delinq_202101`: monthly delinquency amount fields.
- `cb_flag_1` ... `cb_flag_7`: generalized static external adverse-signal indicators.

The modeling code normalizes `delinq_YYYYMM` columns to the month-key interface used by the experiment scripts.

## Split Provenance & Deterministic Reproduction

`data/splits/seed_target_month_splits.csv` records the 39 shared seed/target-month split IDs, sample sizes, positive counts, and SHA-256 index hashes (`train_index_hash`, `test_index_hash`) used across all main and Round-2 experiments. `data.build_shared_split_map` deterministically reconstructs the exact 39 stratified 80/20 splits directly from `data/card_transaction_SSMD.csv`, verified 39/39 by `python src/jtaer_r2_dec28_audit.py` (`results/jtaer_r2/10c_split_provenance_verification.csv`).

## Not Included in Public Repository

- raw institutional extract and raw institutional identifiers
- external validation datasets
- regenerable account-level prediction `.parquet` intermediates (recreated locally by `src/experiments.py`)
- account-level Type A sample exports
