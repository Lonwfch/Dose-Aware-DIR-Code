"""Canonical, source-agnostic Stage-1 scientific data contract."""

from .artifact_loader import Stage1ArtifactError, Stage1ArtifactMetadata, ArrayMetadata, inspect_stage1_artifacts, load_stage1_artifacts
from .artifact_manifest import (
    ArtifactReference,
    DoseArtifactReferences,
    Stage1Manifest,
    Stage1ManifestError,
    load_stage1_manifest,
)
from .dose import (
    DoseCollection,
    DoseComponent,
    DoseSelectionError,
    DoseSelectionSpec,
    SelectedDose,
    resolve_dose_selection,
)
from .dose_provenance import (
    DoseSelectionProvenanceError,
    bind_artifact_hashes,
    validate_dose_selection_provenance,
    validate_requested_selection_against_manifest,
)
from .geometry import GeometryError, SpatialGeometry, same_grid
from .dicom import (
    CanonicalNativeCase, CanonicalProvenance, CanonicalizationError, OrganMapping, SpatialCompatibilityEvidence,
    canonicalize_native_case, load_organ_mapping, load_spatial_compatibility, rasterize_structure_set, resample_native_dose,
    read_nrrd_spatial_volume, write_nrrd_spatial_volume,
    ReconstructionError, Task1C3Provenance, Task1C3Reconstruction, reconstruct_task1c3,
    ArtifactWriterError, write_stage1_artifact_bundle,
    DeformationGrid, MatrixMetadata, RayStationPullTransform, RegistrationError, RigidRegistrationDiagnostic,
    read_deformable_registration, read_rigid_registration,
    DicomIntakeError,
    NativeCT,
    NativeContour,
    NativeDicomCase,
    NativeDoseGeometry,
    NativeDoseGrid,
    NativeROI,
    NativeStructureSet,
)
from .dicom.ct import read_ct_series
from .dicom.dose import read_rt_dose
from .dicom.loader import load_native_dicom_case
from .dicom.rtstruct import read_rt_structure_set
from .provenance_guard import (
    RTStructIdentity,
    RTStructProvenanceError,
    verify_rtstruct_binding,
    verify_stage1_rtstruct_binding,
)

from .types import (
    DOSE_NEGATIVE_TOLERANCE_GY,
    CaseInputs,
    MaskSet,
    SpatialVolume,
    Stage1Provenance,
)

__all__ = [
    "ArtifactReference",
    "ArtifactWriterError",
    "CaseInputs",
    "ReconstructionError", "Task1C3Provenance", "Task1C3Reconstruction", "reconstruct_task1c3",
    "DicomIntakeError",
    "DOSE_NEGATIVE_TOLERANCE_GY",
    "DoseArtifactReferences",
    "DoseCollection",
    "DoseComponent",
    "DoseSelectionError",
    "DoseSelectionSpec",
    "DoseSelectionProvenanceError",
    "GeometryError",
    "MaskSet",
    "DeformationGrid",
    "MatrixMetadata",
    "RayStationPullTransform",
    "RegistrationError",
    "RigidRegistrationDiagnostic",
    "NativeCT",
    "NativeContour",
    "NativeDicomCase",
    "NativeDoseGeometry",
    "NativeDoseGrid",
    "NativeROI",
    "NativeStructureSet",
    "SelectedDose",
    "SpatialGeometry",
    "SpatialVolume",
    "Stage1ArtifactError",
    "Stage1ArtifactMetadata",
    "ArrayMetadata",
    "inspect_stage1_artifacts",
    "Stage1Manifest",
    "Stage1ManifestError",
    "Stage1Provenance",
    "load_native_dicom_case",
    "write_stage1_artifact_bundle",
    "read_deformable_registration",
    "read_rigid_registration",
    "load_stage1_artifacts",
    "load_stage1_manifest",
    "read_ct_series",
    "read_rt_dose",
    "read_rt_structure_set",
    "RTStructIdentity",
    "RTStructProvenanceError",
    "verify_rtstruct_binding",
    "verify_stage1_rtstruct_binding",
    "resolve_dose_selection",
    "bind_artifact_hashes",
    "validate_dose_selection_provenance",
    "validate_requested_selection_against_manifest",
    "same_grid",
]
