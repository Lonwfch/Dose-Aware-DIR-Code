"""Physical, patient-wide sampling of the differentiable DVH objective."""
from __future__ import annotations

from collections.abc import Mapping
import math


PATIENT_DOSE_GRID_V1 = "patient_inclusive_physical_dose_v1"
PATIENT_POSITIVE_REDUCTION_V1 = "positive_patient_grid_samples_sum_over_K_v1"


def patient_dose_bins_v1(upper_gy: float, sample_count: int = 52) -> tuple[float, ...]:
    """Sample [0, U] at K equally spaced physical doses, including U exactly."""
    if type(upper_gy) not in (int, float) or not math.isfinite(upper_gy) or upper_gy <= 0:
        raise ValueError("The patient-wide pre-fit upper dose must be positive and finite")
    if type(sample_count) is not int or sample_count < 2:
        raise ValueError("A physical dose grid needs at least two samples")
    upper_gy = float(upper_gy)
    spacing = upper_gy / (sample_count - 1)
    bins = tuple(k * spacing for k in range(sample_count - 1)) + (upper_gy,)
    if not all(a < b for a, b in zip(bins, bins[1:])):
        raise ValueError("Patient dose grid cannot be represented with distinct samples")
    return bins


def bins_from_patient_grid_v1(spec: Mapping) -> tuple[float, ...]:
    if (not isinstance(spec, Mapping) or set(spec) != {"schema", "upper_gy", "sample_count"}
            or spec["schema"] != PATIENT_DOSE_GRID_V1):
        raise ValueError("Invalid patient-wide physical dose grid declaration")
    return patient_dose_bins_v1(spec["upper_gy"], spec["sample_count"])
