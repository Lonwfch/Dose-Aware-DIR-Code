"""Frozen anatomical confidence mechanics for Task 3A."""
from .types import ConfidenceConfig, FrozenConfidenceMaps, GradientResult, LNCCResult
from .support import combine_coverage
from .gradients import physical_gradient, robust_normalize_gradient
from .intensity import high_hu_confidence
from .lncc_map import local_lncc
from .anatomical_confidence import build_frozen_confidence

__all__ = ["ConfidenceConfig", "FrozenConfidenceMaps", "GradientResult", "LNCCResult", "combine_coverage", "physical_gradient", "robust_normalize_gradient", "high_hu_confidence", "local_lncc", "build_frozen_confidence"]
