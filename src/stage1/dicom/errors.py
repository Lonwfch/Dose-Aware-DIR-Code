from __future__ import annotations

from pathlib import Path


class DicomIntakeError(ValueError):
    """Raised when a native DICOM object violates the Task 1C1a contract."""

    def __init__(self, role: str, path: Path, field: str, detail: str) -> None:
        self.role = str(role)
        self.path = Path(path)
        self.field = str(field)
        self.detail = str(detail)
        super().__init__(f"{self.role} {self.path}: {self.field}: {self.detail}")
