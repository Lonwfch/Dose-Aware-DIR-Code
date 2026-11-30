import os
from dataclasses import dataclass
from pathlib import Path
import re


_RUNTIME_TOKEN = re.compile(r"[A-Za-z0-9_.-]+")
_STAGE1_QA_NAMES = frozenset({"dicom_parse", "canonicalization", "registration", "reconstruction", "artifact_roundtrip"})


def _safe_runtime_token(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or _RUNTIME_TOKEN.fullmatch(value) is None:
        raise ValueError(f"{label} must be a safe runtime identifier: {value!r}")
    return value


@dataclass(frozen=True)
class CaseResultPaths:
    """Canonical persistent runtime paths for one scientific case."""

    case_results_root: Path

    @property
    def stage1_root(self) -> Path:
        return self.case_results_root / "stage1"

    @property
    def stage1_manifest(self) -> Path:
        return self.stage1_root / "manifest.yaml"

    @property
    def stage1_qa_root(self) -> Path:
        return self.stage1_root / "qa"

    def stage1_qa(self, kind: str) -> Path:
        kind = _safe_runtime_token(kind, "stage1 QA kind")
        if kind not in _STAGE1_QA_NAMES:
            raise ValueError(f"unsupported stage1 QA kind: {kind!r}")
        return self.stage1_qa_root / kind

    @property
    def stage2_root(self) -> Path:
        return self.case_results_root / "stage2"

    @property
    def stage2_qa_root(self) -> Path:
        return self.stage2_root / "qa"

    @property
    def confidence_root(self) -> Path:
        return self.stage2_root / "confidence"

    @property
    def confidence_config(self) -> Path:
        return self.confidence_root / "configuration.json"

    @property
    def confidence_qa_root(self) -> Path:
        return self.confidence_root / "qa"

    @property
    def direct_svf_root(self) -> Path:
        return self.backend_root("direct_svf")

    def backend_root(self, backend: str) -> Path:
        """Return the Stage-2 namespace for one validated backend."""
        return self.stage2_root / _safe_runtime_token(backend, "backend")

    def backend_mode_root(self, backend: str, mode: str) -> Path:
        return self.backend_root(backend) / _safe_runtime_token(mode, "mode")

    def backend_mode_run_root(self, backend: str, mode: str, run_id: str) -> Path:
        return self.backend_mode_root(backend, mode) / _safe_runtime_token(run_id, "run_id")

    def mode_root(self, mode: str) -> Path:
        """Compatibility wrapper for the established Direct-SVF backend."""
        return self.backend_mode_root("direct_svf", mode)

    def mode_run_root(self, mode: str, run_id: str) -> Path:
        """Compatibility wrapper for the established Direct-SVF backend."""
        return self.backend_mode_run_root("direct_svf", mode, run_id)


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    project_root_source: str
    data_root: Path
    results_root: Path
    cache_root: Path

    data_root_source: str
    results_root_source: str
    cache_root_source: str

    def for_case(self, case_id: str) -> CaseResultPaths:
        case_id = _safe_runtime_token(case_id, "case_id")
        return CaseResultPaths((self.results_root / case_id).resolve())


def _discover_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_root(
    *,
    explicit: Path | None,
    env_name: str,
    fallback: Path,
) -> tuple[Path, str]:
    if explicit is not None:
        return explicit.expanduser().resolve(), "explicit"

    env_value = os.environ.get(env_name)

    if env_value:
        return Path(env_value).expanduser().resolve(), "environment"

    return fallback.resolve(), "fallback"


def resolve_project_paths(
    *,
    project_root: Path | None = None,
    data_root: Path | None = None,
    results_root: Path | None = None,
    cache_root: Path | None = None,
) -> ProjectPaths:
    if project_root is not None:
        root = project_root.resolve()
        project_root_source = "explicit"
    else:
        root = _discover_project_root()
        project_root_source = "source_discovery"

    resolved_data_root, data_root_source = _resolve_root(
        explicit=data_root,
        env_name="CODE4_DATA_ROOT",
        fallback=root / "data",
    )

    resolved_results_root, results_root_source = _resolve_root(
        explicit=results_root,
        env_name="CODE4_RESULTS_ROOT",
        fallback=root / "results",
    )

    resolved_cache_root, cache_root_source = _resolve_root(
        explicit=cache_root,
        env_name="CODE4_CACHE_ROOT",
        fallback=root / ".cache",
    )

    return ProjectPaths(
        project_root=root,
        project_root_source=project_root_source,
        data_root=resolved_data_root,
        results_root=resolved_results_root,
        cache_root=resolved_cache_root,
        data_root_source=data_root_source,
        results_root_source=results_root_source,
        cache_root_source=cache_root_source,
    )


def validate_data_root(paths: ProjectPaths) -> None:
    if not paths.data_root.exists():
        raise FileNotFoundError(
            f"Data root does not exist: {paths.data_root} "
            f"(source: {paths.data_root_source})"
        )

    if not paths.data_root.is_dir():
        raise NotADirectoryError(
            f"Data root is not a directory: {paths.data_root} "
            f"(source: {paths.data_root_source})"
        )


def validate_project_volume_path(path: Path, *, project_root: Path, label: str) -> Path:
    """Reject a scientific path that resolves to another Windows volume."""
    candidate = Path(path).expanduser().resolve(strict=False)
    root = Path(project_root).expanduser().resolve(strict=False)
    if os.name == "nt" and candidate.anchor.casefold() != root.anchor.casefold():
        raise ValueError(f"{label} must remain on the project volume: {candidate}")
    return candidate


def validate_project_volume_paths(paths: ProjectPaths) -> None:
    """Require data, results, and cache roots to stay on the project volume."""
    for path, label in (
        (paths.data_root, "data_root"),
        (paths.results_root, "results_root"),
        (paths.cache_root, "cache_root"),
    ):
        validate_project_volume_path(path, project_root=paths.project_root, label=label)
