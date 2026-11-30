"""Level-local learning-rate scheduling for the experimental Direct-SVF run.

The scheduler in this module is deliberately independent of the optimizer and
of the objective implementation.  The engine supplies the loss that was
measured for the update that just completed and, when available, the raw dose
term.  Keeping the policy state here makes the cadence, plateau arithmetic,
and level reset rules straightforward to test without constructing a medical
image volume.

The fixed Stage-2 policy does not use this module.  It remains the default in
``Stage2OptimizationConfig``; callers must explicitly select ``adaptive``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Any, Literal


SchedulerAction = Literal["continue", "advance_level", "stop"]


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Validate an integer policy value without silently coercing input."""

    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        qualifier = "positive" if minimum == 1 else f">= {minimum}"
        raise ValueError(f"{name} must be {qualifier}")
    return value


def _require_real(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Validate a finite real policy value without accepting booleans/strings."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if strictly_positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


@dataclass(frozen=True)
class SchedulerLevelConfig:
    """Adaptive policy bounds for one pyramid level."""

    factor: int
    base_lr: float
    min_steps: int
    max_steps: int
    min_lr: float
    window_size: int = 10
    check_interval: int = 10
    plateau_threshold: float = 0.005
    patience: int = 2
    reduction_factor: float = 0.5
    max_reductions: int = 1

    def __post_init__(self) -> None:
        factor = _require_int("scheduler level factor", self.factor, minimum=1)
        base_lr = _require_real("scheduler level base_lr", self.base_lr, strictly_positive=True)
        min_lr = _require_real("scheduler level min_lr", self.min_lr, strictly_positive=True)
        min_steps = _require_int("scheduler level min_steps", self.min_steps, minimum=0)
        max_steps = _require_int("scheduler level max_steps", self.max_steps, minimum=1)
        window_size = _require_int("scheduler level window_size", self.window_size, minimum=1)
        check_interval = _require_int("scheduler level check_interval", self.check_interval, minimum=1)
        plateau_threshold = _require_real("scheduler level plateau_threshold", self.plateau_threshold, minimum=0)
        patience = _require_int("scheduler level patience", self.patience, minimum=1)
        reduction_factor = _require_real("scheduler level reduction_factor", self.reduction_factor)
        max_reductions = _require_int("scheduler level max_reductions", self.max_reductions, minimum=0)
        if min_lr > base_lr:
            raise ValueError("scheduler min_lr cannot exceed base_lr")
        if min_steps > max_steps:
            raise ValueError("scheduler min_steps cannot exceed max_steps")
        if not (0 < reduction_factor < 1):
            raise ValueError("scheduler level reduction_factor must be between zero and one")

    def as_dict(self) -> dict[str, Any]:
        return {
            "factor": int(self.factor),
            "base_lr": float(self.base_lr),
            "min_steps": int(self.min_steps),
            "max_steps": int(self.max_steps),
            "min_lr": float(self.min_lr),
            "window_size": int(self.window_size),
            "check_interval": int(self.check_interval),
            "plateau_threshold": float(self.plateau_threshold),
            "patience": int(self.patience),
            "reduction_factor": float(self.reduction_factor),
            "max_reductions": int(self.max_reductions),
        }


_DEFAULT_LEVELS = (
    SchedulerLevelConfig(4, 0.05, 50, 250, 0.0125, max_reductions=2),
    SchedulerLevelConfig(2, 0.02, 40, 300, 0.005, max_reductions=2),
)


@dataclass(frozen=True)
class AdaptiveSchedulerConfig:
    """Configuration for the approved opt-in adaptive policy.

    Level controls are stored only on ``SchedulerLevelConfig``.  This object
    contains the cross-level numerical safeguard and final-level grace values,
    so an experiment cannot accidentally reinterpret a global value as a
    per-level override.
    """

    epsilon: float = 1e-8
    dose_grace_improvement: float = 0.005
    dose_grace_updates: int = 20
    best_relative_tolerance: float = 1e-6
    levels: tuple[SchedulerLevelConfig, ...] = _DEFAULT_LEVELS

    def __post_init__(self) -> None:
        _require_real("scheduler epsilon", self.epsilon, strictly_positive=True)
        _require_real("scheduler dose_grace_improvement", self.dose_grace_improvement, minimum=0)
        _require_int("scheduler dose_grace_updates", self.dose_grace_updates, minimum=1)
        _require_real("scheduler best_relative_tolerance", self.best_relative_tolerance, minimum=0)
        if not isinstance(self.levels, tuple):
            raise TypeError("scheduler levels must be a tuple")
        if not self.levels:
            raise ValueError("scheduler must define at least one level")
        if any(not isinstance(level, SchedulerLevelConfig) for level in self.levels):
            raise ValueError("scheduler levels must be SchedulerLevelConfig values")
        if len({level.factor for level in self.levels}) != len(self.levels):
            raise ValueError("scheduler level factors must be unique")

    def level(self, factor: int) -> SchedulerLevelConfig:
        """Return the config for ``factor`` or raise a clear validation error."""

        for level in self.levels:
            if level.factor == factor:
                return level
        raise ValueError(f"adaptive scheduler has no configuration for factor {factor}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "epsilon": float(self.epsilon),
            "dose_grace_improvement": float(self.dose_grace_improvement),
            "dose_grace_updates": int(self.dose_grace_updates),
            "best_relative_tolerance": float(self.best_relative_tolerance),
            "levels": [level.as_dict() for level in self.levels],
        }


@dataclass(frozen=True)
class SchedulerDecision:
    """Decision after an update has been measured.

    ``learning_rate`` is the rate used by the update just recorded.  A
    reduction, when present, is reflected in ``next_learning_rate`` and in
    the scheduler's ``current_learning_rate``; this makes the required
    next-update semantics explicit to the engine and to audit consumers.
    """

    action: SchedulerAction
    reason: str | None = None
    learning_rate: float | None = None
    next_learning_rate: float | None = None
    event: dict[str, Any] | None = None


class AdaptiveScheduler:
    """Pure level-local state machine implementing the adaptive contract."""

    def __init__(self, config: AdaptiveSchedulerConfig | None = None) -> None:
        self.config = config or AdaptiveSchedulerConfig()
        self.events: list[dict[str, Any]] = []
        self._level: SchedulerLevelConfig | None = None
        self._level_index: int | None = None
        self._level_start_update: int | None = None
        self._last_update = 0
        self._loss_values: list[float] = []
        self._dose_values: list[float | None] = []
        self._patience_count = 0
        self._reductions_used = 0
        self._current_lr: float | None = None
        self._grace_granted = False
        self._grace_until: int | None = None
        self._grace_losses: list[float] = []
        self._grace_doses: list[float | None] = []
        self._terminal_reason: str | None = None

    @property
    def level_config(self) -> SchedulerLevelConfig:
        if self._level is None:
            raise RuntimeError("start_level must be called before observing updates")
        return self._level

    @property
    def factor(self) -> int | None:
        return None if self._level is None else int(self._level.factor)

    @property
    def current_learning_rate(self) -> float:
        if self._current_lr is None:
            raise RuntimeError("start_level must be called before reading the learning rate")
        return float(self._current_lr)

    @property
    def next_learning_rate(self) -> float:
        return self.current_learning_rate

    @property
    def patience_count(self) -> int:
        return int(self._patience_count)

    @property
    def reductions_used(self) -> int:
        return int(self._reductions_used)

    @property
    def window_values(self) -> tuple[float, ...]:
        return tuple(self._loss_values)

    @property
    def dose_window_values(self) -> tuple[float | None, ...]:
        return tuple(self._dose_values)

    @property
    def grace_granted(self) -> bool:
        return bool(self._grace_granted)

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    @property
    def is_final_level(self) -> bool:
        if self._level is None:
            return False
        return self._level_index == len(self.config.levels) - 1

    @property
    def level_index(self) -> int | None:
        return self._level_index

    @property
    def last_observed_update(self) -> int:
        return int(self._last_update)

    def start_level(self, factor: int) -> None:
        """Reset every policy/window value at a pyramid-level boundary."""

        level = self.config.level(factor)
        self._level = level
        self._level_index = next(
            index for index, item in enumerate(self.config.levels)
            if int(item.factor) == int(factor)
        )
        self._level_start_update = None
        self._last_update = 0
        self._loss_values = []
        self._dose_values = []
        self._patience_count = 0
        self._reductions_used = 0
        self._current_lr = float(level.base_lr)
        self._grace_granted = False
        self._grace_until = None
        self._grace_losses = []
        self._grace_doses = []
        self._terminal_reason = None
        event = {
            "event": "level_start",
            "level_index": int(self._level_index),
            "factor": int(level.factor),
            "base_learning_rate": float(level.base_lr),
            "min_steps": int(level.min_steps),
            "max_steps": int(level.max_steps),
            "window_size": int(level.window_size),
            "check_interval": int(level.check_interval),
            "plateau_threshold": float(level.plateau_threshold),
            "patience": int(level.patience),
            "reduction_factor": float(level.reduction_factor),
            "max_reductions": int(level.max_reductions),
        }
        self.events.append(event)

    def _decision(
        self,
        action: SchedulerAction,
        *,
        reason: str | None = None,
        used_lr: float | None = None,
        event: dict[str, Any] | None = None,
    ) -> SchedulerDecision:
        return SchedulerDecision(
            action=action,
            reason=reason,
            learning_rate=(self.current_learning_rate if used_lr is None else float(used_lr)),
            next_learning_rate=self.current_learning_rate,
            event=event,
        )

    def _termination(
        self,
        reason: str,
        *,
        update: int,
        used_lr: float,
    ) -> SchedulerDecision:
        self._terminal_reason = reason
        event = {
            "event": "termination",
            "update": int(update),
            "reason": reason,
            "level_index": int(self._level_index),
            "factor": int(self.level_config.factor),
        }
        self.events.append(event)
        return self._decision("stop", reason=reason, used_lr=used_lr, event=event)

    @staticmethod
    def _finite(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False

    def _adjacent_medians(self) -> tuple[float, float, float | None, float | None] | None:
        window = int(self.level_config.window_size)
        if len(self._loss_values) < 2 * window:
            return None
        previous = self._loss_values[-2 * window : -window]
        current = self._loss_values[-window:]
        previous_median = float(median(previous))
        current_median = float(median(current))
        previous_dose = self._dose_values[-2 * window : -window]
        current_dose = self._dose_values[-window:]
        if all(value is not None and self._finite(value) for value in previous_dose + current_dose):
            previous_dose_median: float | None = float(median(previous_dose))  # type: ignore[arg-type]
            current_dose_median: float | None = float(median(current_dose))  # type: ignore[arg-type]
        else:
            previous_dose_median = current_dose_median = None
        return previous_median, current_median, previous_dose_median, current_dose_median

    def _plateau_check(self, update: int) -> dict[str, Any] | None:
        if update % int(self.level_config.check_interval) != 0:
            return None
        medians = self._adjacent_medians()
        if medians is None:
            return None
        previous_median, current_median, previous_dose, current_dose = medians
        relative_improvement = (previous_median - current_median) / max(
            abs(previous_median), float(self.config.epsilon)
        )
        plateau = bool(relative_improvement < float(self.level_config.plateau_threshold))
        # Evidence before the minimum is observable but cannot start patience.
        # It is logged for auditability and ignored for action gating.
        if update < int(self.level_config.min_steps):
            self._patience_count = 0
        elif plateau:
            self._patience_count += 1
        else:
            self._patience_count = 0
        event: dict[str, Any] = {
            "event": "plateau_check",
            "update": int(update),
            "level_index": int(self._level_index),
            "factor": int(self.level_config.factor),
            "previous_median": previous_median,
            "current_median": current_median,
            "relative_improvement": float(relative_improvement),
            "plateau": plateau,
            "patience_count": int(self._patience_count),
            "min_steps_reached": bool(update >= int(self.level_config.min_steps)),
        }
        if previous_dose is not None and current_dose is not None:
            event["previous_dose_median"] = previous_dose
            event["current_dose_median"] = current_dose
            dose_improvement = (previous_dose - current_dose) / max(
                abs(previous_dose), float(self.config.epsilon)
            )
            event["dose_improvement"] = float(dose_improvement)
            event["dose_relative_improvement"] = float(dose_improvement)
            event["dose_absolute_improvement"] = float(previous_dose - current_dose)
            event["dose_active_finite"] = True
        else:
            event["dose_active_finite"] = False
        self.events.append(event)
        return event

    def _reduce_lr(self, update: int, event: dict[str, Any], used_lr: float) -> SchedulerDecision:
        old_lr = self.current_learning_rate
        new_lr = max(float(self.level_config.min_lr), old_lr * float(self.level_config.reduction_factor))
        self._current_lr = float(new_lr)
        self._reductions_used += 1
        self._patience_count = 0
        # Windows before and after a learning-rate change must never be
        # compared.  The next adjacent-window pair starts from scratch.
        self._loss_values.clear()
        self._dose_values.clear()
        reduction_event = {
            "event": "lr_reduction",
            "update": int(update),
            "level_index": int(self._level_index),
            "factor": int(self.level_config.factor),
            "old_learning_rate": float(old_lr),
            "new_learning_rate": float(new_lr),
            "reduction_factor": float(self.level_config.reduction_factor),
            "reductions_used": int(self._reductions_used),
            "relative_improvement": event.get("relative_improvement"),
        }
        self.events.append(reduction_event)
        return self._decision("continue", used_lr=used_lr, event=reduction_event)

    def _final_plateau_action(
        self,
        update: int,
        event: dict[str, Any],
        used_lr: float,
    ) -> SchedulerDecision:
        if not self.is_final_level:
            action_event = {
                "event": "level_advance",
                "update": int(update),
                "level_index": int(self._level_index),
                "factor": int(self.level_config.factor),
                "reason": "persistent_plateau_at_min_lr",
            }
            self.events.append(action_event)
            return self._decision(
                "advance_level",
                reason="persistent_plateau_at_min_lr",
                used_lr=used_lr,
                event=action_event,
            )

        # Dose grace is evaluated only at the final-level stop decision and only
        # from the exact pair of windows used for this plateau check.
        dose_improvement = event.get("dose_improvement")
        if (
            not self._grace_granted
            and isinstance(dose_improvement, (int, float))
            and self._finite(dose_improvement)
            and float(dose_improvement) >= float(self.config.dose_grace_improvement)
        ):
            remaining_updates = int(self.level_config.max_steps) - int(update)
            if remaining_updates < int(self.config.dose_grace_updates):
                unavailable_event = {
                    "event": "dose_grace_unavailable_at_safety_ceiling",
                    "update": int(update),
                    "level_index": int(self._level_index),
                    "factor": int(self.level_config.factor),
                    "dose_improvement": float(dose_improvement),
                    "required_grace_updates": int(self.config.dose_grace_updates),
                    "remaining_updates": int(max(remaining_updates, 0)),
                }
                self.events.append(unavailable_event)
                return self._termination(
                    "persistent_plateau_at_min_lr", update=update, used_lr=used_lr
                )
            self._grace_granted = True
            self._grace_until = int(update) + int(self.config.dose_grace_updates)
            self._patience_count = 0
            self._loss_values.clear()
            self._dose_values.clear()
            self._grace_losses = []
            self._grace_doses = []
            grace_event = {
                "event": "dose_grace_started",
                "update": int(update),
                "level_index": int(self._level_index),
                "factor": int(self.level_config.factor),
                "dose_improvement": float(dose_improvement),
                "grace_updates": int(self.config.dose_grace_updates),
                "grace_start_update": int(update) + 1,
                "grace_end_update": int(self._grace_until),
            }
            self.events.append(grace_event)
            return self._decision("continue", used_lr=used_lr, event=grace_event)

        return self._termination(
            "persistent_plateau_at_min_lr", update=update, used_lr=used_lr
        )

    def _observe_dose_grace(
        self,
        update: int,
        *,
        loss_total: float,
        raw_l_dose: float | None,
        used_lr: float,
    ) -> SchedulerDecision:
        """Consume an exact, non-repeatable grace interval and reassess total loss."""

        self._grace_losses.append(float(loss_total))
        self._grace_doses.append(
            float(raw_l_dose)
            if raw_l_dose is not None and self._finite(raw_l_dose)
            else None
        )
        assert self._grace_until is not None
        if (
            update >= int(self.level_config.max_steps)
            and update < int(self._grace_until)
        ):
            outcome = {
                "event": "dose_grace_outcome",
                "update": int(update),
                "level_index": int(self._level_index),
                "factor": int(self.level_config.factor),
                "updates_consumed": int(len(self._grace_losses)),
                "outcome": "truncated_by_safety_ceiling",
            }
            self.events.append(outcome)
            self._grace_until = None
            decision = self._termination(
                "safety_ceiling_not_converged", update=update, used_lr=used_lr
            )
            decision.event["ceiling_converged"] = False
            return decision
        if update < int(self._grace_until):
            return self._decision("continue", used_lr=used_lr)
        half = len(self._grace_losses) // 2
        previous = float(median(self._grace_losses[:half]))
        current = float(median(self._grace_losses[half:]))
        relative_improvement = (previous - current) / max(
            abs(previous), float(self.config.epsilon)
        )
        resumed = bool(relative_improvement >= float(self.level_config.plateau_threshold))
        outcome = {
            "event": "dose_grace_outcome",
            "update": int(update),
            "level_index": int(self._level_index),
            "factor": int(self.level_config.factor),
            "updates_consumed": int(len(self._grace_losses)),
            "previous_median": previous,
            "current_median": current,
            "relative_improvement": float(relative_improvement),
            "outcome": "improvement_resumed" if resumed else "stopped",
        }
        self.events.append(outcome)
        self._loss_values.clear()
        self._dose_values.clear()
        self._patience_count = 0
        if resumed:
            self._grace_until = None
            if update >= int(self.level_config.max_steps):
                decision = self._termination(
                    "safety_ceiling_not_converged", update=update, used_lr=used_lr
                )
                decision.event["ceiling_converged"] = False
                return decision
            return self._decision("continue", used_lr=used_lr, event=outcome)
        if update >= int(self.level_config.max_steps):
            decision = self._termination(
                "safety_ceiling_converged", update=update, used_lr=used_lr
            )
            decision.event["ceiling_converged"] = True
            return decision
        return self._termination(
            "persistent_plateau_after_dose_grace",
            update=update,
            used_lr=used_lr,
        )

    def observe(
        self,
        update: int,
        *,
        loss_total: float,
        raw_l_dose: float | None = None,
        safety_failure: str | None = None,
    ) -> SchedulerDecision:
        """Consume one completed update and return the next scheduler action.

        ``loss_total`` is intentionally the only value used for plateau
        control.  Component losses are accepted only for the final-dose
        safeguard and never affect the plateau decision itself.
        """

        if self._level is None:
            raise RuntimeError("start_level must be called before observing updates")
        update = int(update)
        if (
            update < 0
            or (update == 0 and safety_failure is None)
            or (self._last_update and update <= self._last_update)
        ):
            raise ValueError(
                "scheduler updates must be positive and strictly increasing; "
                "zero is reserved for an initial-state safety failure"
            )
        if self._terminal_reason is not None:
            return self._decision(
                "stop", reason=self._terminal_reason, used_lr=self.current_learning_rate
            )
        if self._level_start_update is None:
            self._level_start_update = update
        self._last_update = update
        used_lr = self.current_learning_rate

        # Safety checks are deliberately first: a bad update must not be
        # hidden by a max-step, plateau, or dose-grace decision.
        if safety_failure:
            return self._termination(str(safety_failure), update=update, used_lr=used_lr)
        if not self._finite(loss_total):
            return self._termination("failed_nonfinite_loss", update=update, used_lr=used_lr)

        if self._grace_until is not None:
            return self._observe_dose_grace(
                update,
                loss_total=float(loss_total),
                raw_l_dose=raw_l_dose,
                used_lr=used_lr,
            )

        self._loss_values.append(float(loss_total))
        self._dose_values.append(
            float(raw_l_dose) if raw_l_dose is not None and self._finite(raw_l_dose) else None
        )
        check_event = self._plateau_check(update)

        # The deterministic ceiling is a safety bound, not a convergence
        # target.  Classify it from the evidence available at the cap.
        if update >= int(self.level_config.max_steps):
            converged = bool(
                check_event is not None
                and check_event.get("plateau")
                and self._patience_count >= int(self.level_config.patience)
                and self._reductions_used >= int(self.level_config.max_reductions)
            )
            reason = (
                "safety_ceiling_converged"
                if converged
                else "safety_ceiling_not_converged"
            )
            decision = self._termination(reason, update=update, used_lr=used_lr)
            decision.event["ceiling_converged"] = converged
            if not self.is_final_level:
                return SchedulerDecision(
                    action="advance_level",
                    reason=reason,
                    learning_rate=decision.learning_rate,
                    next_learning_rate=decision.next_learning_rate,
                    event=decision.event,
                )
            return decision
        if check_event is None:
            return self._decision("continue", used_lr=used_lr)
        if not check_event["plateau"]:
            if self._reductions_used:
                resumed_event = {
                    "event": "improvement_resumed",
                    "update": int(update),
                    "level_index": int(self._level_index),
                    "factor": int(self.level_config.factor),
                    "learning_rate": float(self.current_learning_rate),
                    "relative_improvement": check_event["relative_improvement"],
                    "reductions_used": int(self._reductions_used),
                }
                self.events.append(resumed_event)
                return self._decision("continue", used_lr=used_lr, event=resumed_event)
            return self._decision("continue", used_lr=used_lr, event=check_event)

        # Minimum steps gate actions.  Plateau checks before the minimum are
        # recorded but do not increment patience or trigger transitions.
        if update < int(self.level_config.min_steps):
            return self._decision("continue", used_lr=used_lr, event=check_event)
        if self._patience_count < int(self.level_config.patience):
            return self._decision("continue", used_lr=used_lr, event=check_event)
        if self._reductions_used < int(self.level_config.max_reductions):
            return self._reduce_lr(update, check_event, used_lr)
        return self._final_plateau_action(update, check_event, used_lr)


# Explicit aliases make the policy easy to discover for callers that use the
# Stage-2 terminology rather than the implementation name.
Stage2SchedulerConfig = AdaptiveSchedulerConfig
AdaptiveLevelConfig = SchedulerLevelConfig
LevelScheduler = AdaptiveScheduler


__all__ = [
    "AdaptiveLevelConfig",
    "AdaptiveScheduler",
    "AdaptiveSchedulerConfig",
    "LevelScheduler",
    "SchedulerDecision",
    "SchedulerLevelConfig",
    "Stage2SchedulerConfig",
]
