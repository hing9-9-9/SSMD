# Dataset

`data/card_transaction_SSMD.csv` is the analysis-ready review panel. It is not the raw institutional extract.

## De-Identification

- Raw institutional identifiers are excluded.
- `account_id` and `member_id` are synthetic deterministic review-package IDs generated from row order only; they are not hashes of the raw identifiers.
- External adverse-signal variable names are generalized to `cb_flag_1` through `cb_flag_7`.
- Demographics are retained only as coarse `age_band` and `sex_code` fields for optional queue-diagnostic slices. They are not used to make protected-class legal or intervention-outcome claims.

## Columns

- `account_id`: synthetic account-level ID.
- `member_id`: synthetic member-level ID.
- `age_band`: coarse age band code from the analysis extract.
- `sex_code`: coarse sex code from the analysis extract.
- `delinq_201901` ... `delinq_202101`: monthly delinquency amount fields.
- `cb_flag_1` ... `cb_flag_7`: generalized static external adverse-signal indicators.

The modeling code normalizes `delinq_YYYYMM` columns to the month-key interface used by the experiment scripts.

## Split Provenance

`data/splits/seed_target_month_splits.csv` records the shared seed/target-month split IDs and train/test index hashes used by the main experiments. It does not expose row membership lists.

## Not Included

- raw institutional extract
- raw institutional identifiers
- external validation datasets
- account-level prediction parquet files
- account-level Type A sample exports
