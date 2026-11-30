"""Deterministic Jacobian safety backtracking for fixed-mode Direct-SVF."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

JacobianSafetyCriterion = Literal["det_le_0"]
JacobianSafetyCount = Literal["accepted_safe_updates"]
JacobianSafetyDecayScope = Literal["same_logical_step"]


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        qualifier = "nonnegative" if minimum == 0 else f">= {minimum}"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _require_real(
    name: str,
    value: Any,
    *,
    exclusive_min: float | None = None,
    exclusive_max: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if exclusive_min is not None and result <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}")
    if exclusive_max is not None and result >= exclusive_max:
        raise ValueError(f"{name} must be < {exclusive_max}")
    return result


@dataclass(frozen=True)
class JacobianSafetyBacktrackingConfig:
    """YAML-backed candidate rejection for the fixed 150/100 optimizer."""

    policy_id: str
    criterion: JacobianSafetyCriterion = "det_le_0"
    max_retries_per_accepted_step: int = 5
    learning_rate_decay: float = 0.5
    decay_scope: JacobianSafetyDecayScope = "same_logical_step"
    count: JacobianSafetyCount = "accepted_safe_updates"
    post_level_jacobian_check: bool = True
    run_failure_fold_fraction: float = 1.0e-4

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("jacobian safety policy_id cannot be empty")
        if self.criterion != "det_le_0":
            raise ValueError("jacobian safety criterion must be det_le_0")
        _require_int(
            "max_retries_per_accepted_step",
            self.max_retries_per_accepted_step,
            minimum=0,
        )
        _require_real(
            "learning_rate_decay",
            self.learning_rate_decay,
            exclusive_min=0.0,
            exclusive_max=1.0,
        )
        if self.count != "accepted_safe_updates":
            raise ValueError("jacobian safety count must be accepted_safe_updates")
        if self.decay_scope != "same_logical_step":
            raise ValueError("jacobian safety decay_scope must be same_logical_step")
        if self.post_level_jacobian_check is not True:
            raise ValueError("jacobian safety post_level_jacobian_check must be true")
        _require_real(
            "run_failure_fold_fraction",
            self.run_failure_fold_fraction,
            exclusive_min=0.0,
            exclusive_max=1.0,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_id": str(self.policy_id),
            "criterion": str(self.criterion),
            "max_retries_per_accepted_step": int(self.max_retries_per_accepted_step),
            "learning_rate_decay": float(self.learning_rate_decay),
            "decay_scope": str(self.decay_scope),
            "count": str(self.count),
            "post_level_jacobian_check": bool(self.post_level_jacobian_check),
            "run_failure_fold_fraction": float(self.run_failure_fold_fraction),
        }
