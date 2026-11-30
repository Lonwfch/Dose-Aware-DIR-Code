"""Fail-closed binding checks for RTSTRUCT-dependent Stage-1 artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any

from src.config.identity import identities_match
from src.stage1.artifact_manifest import Stage1ManifestError, load_stage1_manifest
from src.stage1.dicom.rtstruct import read_rt_structure_set
from src.runtime.paths import _is_reparse_point, assert_no_reparse_in_chain


class RTStructProvenanceError(ValueError):
    """Raised when a current RTSTRUCT cannot be bound to a Stage-1 manifest."""


_SHA256 = re.compile(r"[0-9a-f]{64}")
_BINDING_KEYS = frozenset(
    {"source_path", "sha256", "sop_instance_uid", "frame_of_reference_uids"}
)


@dataclass(frozen=True)
class RTStructIdentity:
    source_path: Path
    sha256: str
    sop_instance_uid: str
    frame_of_reference_uids: tuple[str, ...]

    @classmethod
    def from_path(cls, path: Path) -> "RTStructIdentity":
        source = Path(path).expanduser().absolute()
        try:
            assert_no_reparse_in_chain(source, "RTSTRUCT provenance source")
        except Exception as exc:
            if isinstance(exc, RTStructProvenanceError):
                raise
            raise RTStructProvenanceError(str(exc)) from exc
        try:
            if _is_reparse_point(source):
                raise RTStructProvenanceError(f"RTSTRUCT reparse point is not allowed: {source}")
            if not source.is_file():
                raise RTStructProvenanceError(f"RTSTRUCT is not a regular file: {source}")
            structure = read_rt_structure_set(source)
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest = digest.hexdigest()
        except RTStructProvenanceError:
            raise
        except Exception as exc:
            raise RTStructProvenanceError(f"could not inspect RTSTRUCT {source}: {exc}") from exc
        return cls(
            source_path=source,
            sha256=digest,
            sop_instance_uid=structure.sop_instance_uid,
            frame_of_reference_uids=tuple(structure.frame_of_reference_uids),
        )


def _fail(message: str) -> RTStructProvenanceError:
    return RTStructProvenanceError(message)


def _validated_binding(provenance: Mapping[str, Any], role: str) -> Mapping[str, Any]:
    binding = provenance.get("rtstruct_binding")
    if not isinstance(binding, Mapping):
        raise _fail("Stage-1 manifest is missing an RTSTRUCT provenance binding")
    if set(binding) != {"schema_version", "moving", "fixed"} or binding.get("schema_version") != 1:
        raise _fail("RTSTRUCT provenance binding schema is invalid")
    selected = binding.get(role)
    if not isinstance(selected, Mapping) or set(selected) != _BINDING_KEYS:
        raise _fail(f"RTSTRUCT provenance binding for {role} is invalid")
    if not isinstance(selected["source_path"], str) or not selected["source_path"]:
        raise _fail(f"RTSTRUCT provenance binding for {role} has no source path")
    if not isinstance(selected["sha256"], str) or _SHA256.fullmatch(selected["sha256"]) is None:
        raise _fail(f"RTSTRUCT provenance binding for {role} has an invalid SHA-256")
    if not isinstance(selected["sop_instance_uid"], str) or not selected["sop_instance_uid"]:
        raise _fail(f"RTSTRUCT provenance binding for {role} has no SOP Instance UID")
    frames = selected["frame_of_reference_uids"]
    if (
        not isinstance(frames, (list, tuple))
        or not frames
        or any(not isinstance(frame, str) or not frame for frame in frames)
        or len(set(frames)) != len(frames)
    ):
        raise _fail(f"RTSTRUCT provenance binding for {role} has invalid FrameOfReferenceUIDs")
    return selected


def verify_rtstruct_binding(
    provenance: Mapping[str, Any], *, role: str, rtstruct_path: Path
) -> RTStructIdentity:
    """Verify a current RTSTRUCT against the immutable binding in a manifest."""
    if role not in {"moving", "fixed"}:
        raise _fail(f"unsupported RTSTRUCT binding role: {role}")
    if not isinstance(provenance, Mapping):
        raise _fail("Stage-1 manifest provenance is not a mapping")
    expected = _validated_binding(provenance, role)
    actual = RTStructIdentity.from_path(rtstruct_path)
    if not identities_match(expected["sop_instance_uid"], actual.sop_instance_uid):
        raise _fail(f"RTSTRUCT {role} SOP Instance UID does not match the Stage-1 binding")
    if tuple(expected["frame_of_reference_uids"]) != actual.frame_of_reference_uids:
        raise _fail(f"RTSTRUCT {role} FrameOfReferenceUIDs do not match the Stage-1 binding")
    if expected["sha256"] != actual.sha256:
        raise _fail(f"RTSTRUCT {role} SHA-256 does not match the Stage-1 binding")
    return actual


def verify_stage1_rtstruct_binding(
    manifest_path: Path, *, role: str, rtstruct_path: Path
) -> RTStructIdentity:
    """Load a strict Stage-1 manifest and verify one current RTSTRUCT binding."""
    try:
        manifest = load_stage1_manifest(Path(manifest_path))
    except Stage1ManifestError as exc:
        raise RTStructProvenanceError(f"could not load Stage-1 manifest for RTSTRUCT binding: {exc}") from exc
    return verify_rtstruct_binding(manifest.provenance, role=role, rtstruct_path=rtstruct_path)


__all__ = [
    "RTStructIdentity",
    "RTStructProvenanceError",
    "verify_rtstruct_binding",
    "verify_stage1_rtstruct_binding",
]
