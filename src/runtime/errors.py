from __future__ import annotations


class RuntimeGuardError(RuntimeError):
    """A local filesystem or writer lease guard failure."""

    def __init__(self, code: str, message: str):
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"{self.code}: {self.message}")
