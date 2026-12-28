# Legacy Pre-Tie-Break-Unification Outputs

This directory archives the Round-1 / pre-tie-break-unification CSV files from `results/ablation/`, `results/decision_support/`, `results/factorial/`, and `results/internal/` prior to unifying all fixed-capacity top-$k$ queue selectors to `metrics.monitoring_topk_indices` (descending score, ascending original customer index `orig_idx` tie-break).

- **Historical role**: Kept solely as a provenance baseline for comparing pre-unification outputs (`np.argsort(score)[::-1]` or shuffled-order `np.argsort(-score, kind="stable")`) against the final manuscript tables via `python src/jtaer_r2_dec28_audit.py`.
- **Primary results**: All active files directly under `results/{ablation,decision_support,factorial,internal,jtaer_r2}/` use the unified `monitoring_topk_indices` convention and match every table in the final JTAER Round-2 manuscript (`Tables 1–10` and `Tables A1–A14`).
