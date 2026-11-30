"""Identity comparison policy shared by source and result boundaries.

Identity values are persisted exactly as supplied.  The case-folded key is
only for compatibility checks, so legacy artifacts are accepted without
rewriting their stored/display spelling.
"""

from __future__ import annotations

from typing import Any

__all__ = ["canonical_identity", "identities_match"]


def canonical_identity(value: Any) -> str:
    """Return a comparison-only, case-insensitive identity key."""
    if not isinstance(value, str):
        raise TypeError("identity values must be strings")
    return value.casefold()


def identities_match(actual: Any, expected: Any) -> bool:
    """Compare identity values without changing either persisted value."""
    if not isinstance(actual, str) or not isinstance(expected, str):
        return False
    return canonical_identity(actual) == canonical_identity(expected)
