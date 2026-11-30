"""Read-only evaluation utilities for completed Stage-2 runs."""

from src.evaluation.backfill import (
    GATEE_ORGANS,
    backfill_completed_run,
    backfill_gatee_comparison,
    load_completed_run_result,
)
from src.evaluation.context import EvaluationContext, build_evaluation_context
from src.evaluation.dose_3d import organ_dose_difference_stats, write_organ_dose_gallery
from src.evaluation.dose_volume import (
    d_mean,
    dose_at_volume_fraction,
    dvh_curve_mae,
    dvh_curve_rmse,
    volume_receiving_at_least,
)
from src.evaluation.dvh_comparison import resolve_evaluation_organs, write_dvh_comparison
from src.evaluation.field_qa import load_field_qa_summary
from src.evaluation.hard_dvh import hard_dvh
from src.evaluation.kaichen_spatial import evaluate_kaichen_spatial
from src.evaluation.organ_volume import (
    MASK_OCCUPANCY_THRESHOLD,
    compute_organ_volume_metrics,
    mask_volume_cc,
    stage2_warped_mask,
    voxel_volume_cc,
)
from src.evaluation.reporting import build_organ_summary, write_comparison_rollup, write_run_evaluation_report
from src.evaluation.run_evaluation import evaluate_completed_run

__all__ = [
    "GATEE_ORGANS",
    "EvaluationContext",
    "backfill_completed_run",
    "backfill_gatee_comparison",
    "MASK_OCCUPANCY_THRESHOLD",
    "build_organ_summary",
    "compute_organ_volume_metrics",
    "build_evaluation_context",
    "d_mean",
    "dose_at_volume_fraction",
    "dvh_curve_mae",
    "dvh_curve_rmse",
    "evaluate_completed_run",
    "evaluate_kaichen_spatial",
    "hard_dvh",
    "load_completed_run_result",
    "load_field_qa_summary",
    "mask_volume_cc",
    "organ_dose_difference_stats",
    "resolve_evaluation_organs",
    "stage2_warped_mask",
    "volume_receiving_at_least",
    "voxel_volume_cc",
    "write_comparison_rollup",
    "write_dvh_comparison",
    "write_organ_dose_gallery",
    "write_run_evaluation_report",
]
