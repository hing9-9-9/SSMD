# Description: Defines model configurations and paired-comparison specifications.
# Input: No runtime input.
# Output: Configuration objects consumed by experiment scripts.
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    config_id: str
    loss: str
    group_level: int
    type_feature: bool
    per_type_thresh: bool
    arch: str
    decay_mode: str = "raw"
    use_platt: bool = False
    arch_layers: int = 0
    severity_head: str = "log_huber"

    def to_dict(self) -> dict:
        return asdict(self)


MODEL_CONFIGS = [
    ExperimentConfig("A_BCE_G0", "bce", 0, False, False, "A", "raw", False, 0),
    ExperimentConfig("A_Focal_G0", "focal", 0, False, False, "A", "raw", False, 0),
    ExperimentConfig("A_Focal_G0_RawAmount", "focal", 0, False, False, "A", "raw", False, 0, "raw_huber"),
    ExperimentConfig("A_Focal_G0_HistSeverity", "focal", 0, False, False, "A", "raw", False, 0, "history_positive_mean"),
    ExperimentConfig("A_Focal_G1", "focal", 1, False, False, "A", "raw", False, 0),
    ExperimentConfig("A_Focal_G1T", "focal", 1, False, True, "A", "raw", False, 0),
    ExperimentConfig("A_Focal_G1F", "focal", 1, True, False, "A", "raw", False, 0),
    ExperimentConfig("A_Focal_G2", "focal", 1, True, True, "A", "raw", False, 0),
]


MODEL_SIGNIFICANCE_COMPARISONS = [
    ("Focal_vs_BCE", "A_BCE_G0", "A_Focal_G0"),
    ("LogDefault_vs_RawAmount", "A_Focal_G0_RawAmount", "A_Focal_G0"),
    ("HistSeverity_vs_G0", "A_Focal_G0", "A_Focal_G0_HistSeverity"),
    ("LogDefault_vs_HistSeverity", "A_Focal_G0_HistSeverity", "A_Focal_G0"),
    ("G1_vs_G0", "A_Focal_G0", "A_Focal_G1"),
    ("G1T_vs_G1", "A_Focal_G1", "A_Focal_G1T"),
    ("G1F_vs_G1", "A_Focal_G1", "A_Focal_G1F"),
    ("G2_vs_G0", "A_Focal_G0", "A_Focal_G2"),
]


# ---------------------------------------------------------------------------
# Paper naming protocol: Family_Objective_Modifier (each slot <= 5 values).
#   Family    : TP (two-part GBDT); single-token baselines Tweedie, HistMean, Lasso.
#   Objective : BCE, F20 (focal gamma=2.0), F05 (focal gamma=0.5);
#               suffix "i" marks isotonic calibration (F20i, F05i).
#   Modifier  : G0 (none), G1 (group weights), G2 (weights + type feature;
#               per-type thresholds are operating-point columns, not models),
#               Flg (+static external flags), Drv (+derived summaries).
#               Factorial rows all use G1 group weights.
# Internal config ids are retained for artifact provenance; this map gives the
# manuscript-facing name for every reported configuration.
# ---------------------------------------------------------------------------
PAPER_MODEL_NAMES = {
    # Main internal bundle
    "A_BCE_G0": "TP_BCE_G0",
    "A_Focal_G0": "TP_F20_G0",
    "A_Focal_G1": "TP_F20_G1",
    "A_Focal_G1T": "TP_F20_G1",   # merged: identical to G1 before thresholding
    "A_Focal_G1F": "TP_F20_G2",   # merged: identical to G2 before thresholding
    "A_Focal_G2": "TP_F20_G2",
    "HistoryMean": "HistMean",
    "LASSO_two_part": "Lasso",
    # Two-part vs one-stage ablation bundle
    "TP_BCE_G0": "TP_BCE_G0",
    "TP_Focal_G0": "TP_F20_G0",
    "OS_Tweedie_G0": "Tweedie",
    # Factorial bundle (gamma tag, feature set, calibration)
    "G20_V0_none": "TP_F20_G1",
    "G20_V0_iso": "TP_F20i_G1",
    "G05_V0_none": "TP_F05_G1",
    "G05_V0_iso": "TP_F05i_G1",
    "G20_V3_none": "TP_F20_Flg",
    "G20_V1_none": "TP_F20_Drv",
    "BCE_V0_none": "TP_BCE_G1",
    "BCE_V0_iso": "TP_BCEi_G1",
}


def paper_model_name(config_id: str) -> str:
    return PAPER_MODEL_NAMES.get(config_id, config_id)
