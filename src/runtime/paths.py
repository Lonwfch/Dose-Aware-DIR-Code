from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import re
import stat

from .errors import RuntimeGuardError


_DRIVE_PATH = re.compile(r"^[A-Za-z]:")
_WINDOWS_FORBIDDEN_CHARS = frozenset('<>:"|?*')
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{index}" for index in range(1, 10)}
    | {f"lpt{index}" for index in range(1, 10)}
)


def safe_relative_path(value: str, label: str) -> PurePosixPath:
    """Normalize a portable relative path and reject traversal/absolute forms."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or normalized.startswith("//") or normalized.startswith("~"):
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} must be relative: {value!r}")
    if _DRIVE_PATH.match(normalized):
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} must not contain a drive: {value!r}")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} contains an unsafe component: {value!r}")
    for part in parts:
        if any(ord(character) < 32 or character in _WINDOWS_FORBIDDEN_CHARS for character in part):
            raise RuntimeGuardError("PATH_ESCAPE", f"{label} contains a Windows-unsafe component: {value!r}")
        if part != part.rstrip(" ."):
            raise RuntimeGuardError("PATH_ESCAPE", f"{label} contains a Windows-aliased component: {value!r}")
        device_stem = part.split(".", 1)[0].casefold()
        if device_stem in _WINDOWS_DEVICE_NAMES:
            raise RuntimeGuardError("PATH_ESCAPE", f"{label} contains a reserved Windows device name: {value!r}")
    return PurePosixPath(*parts)


def _is_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        attributes = getattr(path.stat(follow_symlinks=False), "st_file_attributes", 0)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RuntimeGuardError("REPARSE_POINT", f"cannot inspect path for reparse points: {path}") from exc
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def assert_no_reparse_in_chain(path: Path, label: str) -> None:
    """Reject reparse points in every existing component of a control path."""
    candidate = Path(path).expanduser().absolute()
    current = candidate
    while True:
        if _is_reparse_point(current):
            raise RuntimeGuardError("REPARSE_POINT", f"unexpected reparse point in {label}: {current}")
        if current.parent == current:
            return
        current = current.parent


def assert_no_unexpected_reparse_points(root: Path, candidate: Path, label: str) -> None:
    """Reject symlink/reparse descendants while allowing the explicit root itself."""
    root_abs = Path(root).expanduser().absolute()
    candidate_abs = Path(candidate).expanduser().absolute()
    try:
        relative = candidate_abs.relative_to(root_abs)
    except ValueError as exc:
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} is outside its root") from exc
    current = root_abs
    for component in relative.parts:
        current = current / component
        if _is_reparse_point(current):
            raise RuntimeGuardError("REPARSE_POINT", f"unexpected reparse point in {label}: {current}")


def assert_contained(root: Path, candidate: Path, label: str) -> Path:
    """Return a resolved candidate only when it stays inside a trusted root."""
    assert_no_reparse_in_chain(root, f"{label} root")
    root_resolved = Path(root).expanduser().resolve(strict=True)
    candidate_abs = Path(candidate).expanduser().absolute()
    try:
        candidate_abs.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} is outside root {root_resolved}") from exc
    assert_no_unexpected_reparse_points(root_resolved, candidate_abs, label)
    resolved = candidate_abs.resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeGuardError("PATH_ESCAPE", f"{label} resolves outside root {root_resolved}") from exc
    return resolved
