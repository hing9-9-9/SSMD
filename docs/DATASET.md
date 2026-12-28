# Dataset

`data/card_transaction_SSMD.csv` is the de-identified analysis-ready review panel (not the raw institutional extract). Due to institutional and external credit-bureau disclosure restrictions and longitudinal re-identification risk, this file and `data/splits/seed_target_month_splits.csv` are excluded from the public repository and may be provided by the corresponding author upon reasonable request subject to applicable institutional approvals. Specifically, an aggregate `k`-anonymity check (`results/jtaer_r2/10c_panel_reidentification_risk_summary.csv`) confirms that even after removing `account_id` and `member_id`, **99.77%** (`25,556 / 25,616`) of customers with at least one positive monthly delinquency balance are `k = 1` unique longitudinal trajectories (**98.61%** even after also dropping `age_band` and `sex_code`, and **98.28%** on the 25 exact-KRW monthly balances alone). Under Korean credit-information regulations and dual card-issuer/external-bureau terms, open-internet release of such pseudonymized longitudinal records is not permitted without formal anonymization adequacy review and written dual-party release authorization. To verify the complete pipeline without institutional data, run `python src/synthetic_demo.py`; the 39 outer train/test splits are deterministically defined in code by `data.build_shared_split_map`, and all 675 month–seed evaluation rows (`09c` and `09i`) are hosted publicly under `results/jtaer_r2/`.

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

## Split Provenance

`data/splits/seed_target_month_splits.csv` records the shared seed/target-month split IDs and train/test index hashes used by the main experiments. It does not expose row membership lists.

## Not Included in Public Repository

- `data/card_transaction_SSMD.csv` (restricted panel; available upon reasonable request)
- `data/splits/seed_target_month_splits.csv` (restricted split provenance; available upon reasonable request)
- raw institutional extract
- raw institutional identifiers
- external validation datasets
- account-level prediction parquet files
- account-level Type A sample exports
