# Description: Defines repository-relative paths and panel-data resolution helpers.
# Input: Optional user-provided data path.
# Output: Stable Path objects for source data and result folders.
from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent

RESULTS_ROOT = REPO_ROOT / "results"
DATA_PROFILE_DIR = RESULTS_ROOT / "data_profile"
INTERNAL_RESULTS_DIR = RESULTS_ROOT / "internal"
DECISION_SUPPORT_DIR = RESULTS_ROOT / "decision_support"
ABLATION_DIR = RESULTS_ROOT / "ablation"
TYPE_A_GAP_DIR = RESULTS_ROOT / "type_a_gap"
FACTORIAL_DIR = RESULTS_ROOT / "factorial"
FACTORIAL_PREDICTIONS_DIR = FACTORIAL_DIR / "predictions"
FIGURES_DIR = RESULTS_ROOT / "figures"
PREDICTIONS_DIR = INTERNAL_RESULTS_DIR / "predictions"

PANEL_DATA_CANDIDATES = [
    REPO_ROOT / "data" / "card_transaction_SSMD.csv",
    REPO_ROOT / "card_transaction_SSMD.csv",
]

def ensure_result_dirs() -> None:
    for path in (
        RESULTS_ROOT,
        DATA_PROFILE_DIR,
        INTERNAL_RESULTS_DIR,
        DECISION_SUPPORT_DIR,
        ABLATION_DIR,
        TYPE_A_GAP_DIR,
        FACTORIAL_DIR,
        FACTORIAL_PREDICTIONS_DIR,
        FIGURES_DIR,
        PREDICTIONS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def resolve_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def repo_relative(path: str | Path) -> str:
    """Return a stable path relative to the review-package repository root."""
    candidate = Path(path)
    try:
        return str(candidate.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(candidate)


def resolve_panel_path(custom_path: str | Path | None = None) -> Path:
    if custom_path is not None:
        path = Path(custom_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Panel data file not found: {path}")
        return path

    path = resolve_first_existing(PANEL_DATA_CANDIDATES)
    if path is None:
        raise FileNotFoundError(
            "Panel data file not found. Expected one of: "
            + ", ".join(str(p) for p in PANEL_DATA_CANDIDATES)
        )
    return path
