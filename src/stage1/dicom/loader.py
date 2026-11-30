from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .ct import read_ct_series
from .dose import read_rt_dose
from .errors import DicomIntakeError
from .rtstruct import read_rt_structure_set
from .types import NativeDicomCase


def load_native_dicom_case(source) -> NativeDicomCase:
    """Load exactly the configured native DICOM objects for one resolved case.

    Registration is intentionally preserved as a path only; no registration or
    scientific artifact is parsed at this boundary.
    """
    if getattr(source, "source_type", None) != "dicom_raystation":
        raise DicomIntakeError("native case", Path(getattr(source, "manifest_path", "<unknown>")), "source_type", "must be dicom_raystation")
    inputs = getattr(source, "inputs", {})
    required = ("moving_ct", "fixed_ct", "moving_doses", "moving_structures", "fixed_structures", "registration")
    missing = [name for name in required if name not in inputs]
    if missing:
        raise DicomIntakeError("native case", Path(getattr(source, "manifest_path", "<unknown>")), missing[0], "required resolved input is missing")
    moving_doses = inputs["moving_doses"]
    if not isinstance(moving_doses, Mapping) or not moving_doses:
        raise DicomIntakeError("native case", Path(getattr(source, "manifest_path", "<unknown>")), "moving_doses", "must be a non-empty configured mapping")
    try:
        moving_ct = read_ct_series(Path(inputs["moving_ct"]))
        fixed_ct = read_ct_series(Path(inputs["fixed_ct"]))
        dose_objects = {dose_id: read_rt_dose(Path(moving_doses[dose_id])) for dose_id in sorted(moving_doses)}
        moving_structures = read_rt_structure_set(Path(inputs["moving_structures"]))
        fixed_structures = read_rt_structure_set(Path(inputs["fixed_structures"]))
    except DicomIntakeError:
        raise
    return NativeDicomCase(
        moving_ct=moving_ct,
        fixed_ct=fixed_ct,
        moving_doses=dose_objects,
        moving_structures=moving_structures,
        fixed_structures=fixed_structures,
        registration_path=Path(inputs["registration"]),
        source_path=Path(getattr(source, "data_root", Path("."))),
    )
