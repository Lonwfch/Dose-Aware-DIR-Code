"""Limited-memory coefficient optimization for the opt-in displacement arm.

The callback owns the scientific objective and safety tests. Only a complete,
safe, Armijo-decreasing proposal changes accepted state. History is coefficient
size, never dense image size. No wall-clock timeout defines convergence.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from copy import deepcopy
import hashlib
import json
from typing import Callable, Any
import math
import time
import torch


@dataclass(frozen=True)
class DisplacementOptimizerConfig:
    max_steps: int
    min_steps: int = 5
    history_size: int = 5
    max_update_mm: float = 1.0
    max_retries: int = 5
    backtracking_decay: float = 0.5
    armijo: float = 1e-4
    gradient_tolerance: float = 1e-5
    relative_loss_tolerance: float = 1e-4
    step_tolerance_mm: float = 0.05
    patience: int = 3
    convergence_policy: str = "gradient_or_plateau_v1"

    def __post_init__(self):
        for name in ("max_steps", "min_steps", "history_size", "max_retries", "patience"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "max_retries" else 1):
                raise ValueError(f"{name} must be a bounded nonnegative integer")
        if self.min_steps > self.max_steps or self.history_size > 20 or self.max_steps > 300:
            raise ValueError("invalid step/history budget")
        for name in ("max_update_mm", "gradient_tolerance", "relative_loss_tolerance", "step_tolerance_mm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        if self.backtracking_decay != 0.5 or not 0 < self.armijo < 0.5:
            raise ValueError("invalid line-search contract")
        if self.convergence_policy not in {"gradient_or_plateau_v1", "plateau_required_v2"}:
            raise ValueError("invalid convergence policy")


def _checked_evaluation(evaluate, parameter):
    value, gradient, diagnostics = evaluate()
    if not isinstance(gradient, torch.Tensor) or gradient.shape != parameter.shape:
        raise ValueError("objective gradient must match displacement controls")
    if not math.isfinite(float(value)) or not bool(torch.isfinite(gradient).all()):
        raise FloatingPointError("nonfinite displacement objective or gradient")
    return float(value), gradient.detach().clone(), diagnostics


def _compact_scalar_map(value, *, expected_keys=None, max_items=8):
    if type(value) is not dict or len(value) > max_items:
        return "NOT_RECORDED"
    if expected_keys is not None and set(value) != set(expected_keys):
        return "NOT_RECORDED"
    result = {}
    for key, item in value.items():
        if type(key) is not str or type(item) not in (int, float) or not math.isfinite(float(item)):
            return "NOT_RECORDED"
        result[key] = float(item)
    return result


def _compact_candidate_diagnostics(diagnostics):
    diagnostics = diagnostics if type(diagnostics) is dict else {}
    terms = diagnostics.get("terms")
    dose = terms.get("dose") if type(terms) is dict else None
    dose = dose if type(dose) is dict else {}
    return {
        "semantics": "post_candidate_objective_evaluation_for_proposed_state",
        "raw_components": _compact_scalar_map(diagnostics.get("raw")),
        "weighted_components": _compact_scalar_map(diagnostics.get("weighted")),
        "primary_whole_organ_relative_per_organ_losses": _compact_scalar_map(
            dose.get("per_organ_losses"),
            expected_keys=("Heart", "Lung_L", "Lung_R", "SpinalCanal", "esophagus"), max_items=5,
        ),
    }


def _largest_update_mm(value):
    if value.ndim >= 2 and value.shape[1] == 3:
        return float(torch.linalg.vector_norm(value, dim=1).max())
    return float(value.abs().max())


def _optimizer_config_contract(config):
    # The work-window length does not change an accepted numerical update.
    return {key: value for key, value in asdict(config).items() if key != "max_steps"}


def _validated_optimizer_state_v1(state, parameter, config, *, completed_level=False,
                                  allowed_statuses=None):
    """Reject malformed state before changing controls or invoking callbacks."""
    expected = _optimizer_config_contract(config)
    if (type(state) is not dict or state.get("schema") != "displacement_lbfgs_state_v2"
            or type(state.get("config_contract")) is not dict
            or set(state["config_contract"]) != set(expected)
            or any(type(state["config_contract"][key]) is not type(value)
                   or state["config_contract"][key] != value for key, value in expected.items())):
        raise ValueError("resume optimizer configuration/schema differs")
    if completed_level:
        if state.get("status") != "converged_loss_and_step":
            raise ValueError("completed-level validation requires raw converged_loss_and_step state")
    elif allowed_statuses is not None:
        if state.get("status") not in allowed_statuses:
            raise ValueError("optimizer state status is outside its explicit validation scope")
    elif state.get("status") not in {"running", "continuation_required"}:
        raise ValueError("resume requires a running or continuation state")
    for key in ("accepted_steps", "stale_steps", "attempted_steps", "function_evaluations", "safety_evaluations"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError("resume counter is invalid: " + key)
    if (state["stale_steps"] > state["accepted_steps"]
            or state["accepted_steps"] > state["attempted_steps"]
            or state["function_evaluations"] < 1 or state["safety_evaluations"] < 1):
        raise ValueError("resume counters are inconsistent")
    for key in ("loss", "start_loss", "duration_seconds"):
        if type(state.get(key)) not in (int, float) or not math.isfinite(state[key]):
            raise ValueError("resume scalar is invalid: " + key)
    if state["duration_seconds"] < 0 or type(state.get("diagnostics")) is not dict:
        raise ValueError("resume duration/diagnostics is invalid")
    for key in ("last_relative_loss_change", "last_max_update_mm"):
        item = state.get(key)
        if item is not None and (type(item) not in (int, float) or not math.isfinite(item) or item < 0):
            raise ValueError("resume plateau diagnostic is invalid")
    def tensor(value):
        if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())):
            raise ValueError("resume tensor shape/dtype/finiteness differs")
        if completed_level:
            return value.detach()
        return value.detach().to(device=parameter.device).clone()
    controls = tensor(state.get("controls")); gradient = tensor(state.get("gradient"))
    if type(state.get("pairs")) is not list or len(state["pairs"]) > config.history_size:
        raise ValueError("resume L-BFGS history is invalid")
    pairs = []
    for pair in state["pairs"]:
        if (type(pair) is not dict or set(pair) != {"s", "y", "rho"}
                or type(pair["rho"]) not in (int, float)
                or not math.isfinite(pair["rho"]) or pair["rho"] <= 0):
            raise ValueError("resume L-BFGS pair is invalid")
        pairs.append((tensor(pair["s"]), tensor(pair["y"]), pair["rho"]))
    return controls, gradient, pairs


def _validated_resume(state, parameter, config):
    """The ordinary optimizer still accepts only within-level running states."""
    return _validated_optimizer_state_v1(state, parameter, config)


def validate_completed_displacement_state_v1(state, parameter, config):
    """Validate full completed state without carrying its history to another level.

    All original config/counter/tensor/gradient/L-BFGS checks are shared. This
    path performs no update, objective, device transfer or tensor cloning and
    cannot be selected by minimize_displacement_controls.
    """
    controls, _, _ = _validated_optimizer_state_v1(state, parameter, config, completed_level=True)
    if (state['accepted_steps'] < config.min_steps or state['stale_steps'] < config.patience
            or state['last_relative_loss_change'] is None or state['last_max_update_mm'] is None
            or state['last_relative_loss_change'] > config.relative_loss_tolerance
            or state['last_max_update_mm'] > config.step_tolerance_mm):
        raise ValueError('completed-level state lacks the original genuine plateau')
    return controls


def validate_failed_line_search_displacement_state_v1(state, parameter, config):
    """Validate a closed failed search state for explicit, proof-bound adoption.

    This does not make the state resumable as-is; callers must separately
    validate its rejected-trial proof and restored-state safety before moving
    controls into the next level.
    """
    controls, _, _ = _validated_optimizer_state_v1(
        state, parameter, config, allowed_statuses={"failed_line_search"})
    if (type(state.get("attempted_steps")) is not int
            or state["attempted_steps"] != state["accepted_steps"] + 1):
        raise ValueError("failed line-search state is not at one unaccepted trial step")
    return controls

def _descent_direction_v1(gradient, pairs, config, *, origin=None):
    """The original two-loop arithmetic, also used to authenticate pending work."""
    if origin == "gradient_fallback_v1":
        if pairs:
            raise ValueError("fallback pending direction cannot retain L-BFGS history")
        direction = -gradient
        selected_origin = origin
    else:
        q = gradient.clone(); alphas = []
        for s, y, rho in reversed(pairs):
            alpha = rho * float((s * q).sum())
            alphas.append(alpha); q.add_(y, alpha=-alpha)
        if pairs:
            s, y, _ = pairs[-1]
            scale = float((s * y).sum()) / max(float((y * y).sum()), 1e-30)
        else:
            scale = config.max_update_mm / max(_largest_update_mm(gradient), 1e-30)
        direction = q * scale
        for (s, y, rho), alpha in zip(pairs, reversed(alphas)):
            beta = rho * float((y * direction).sum())
            direction.add_(s, alpha=alpha - beta)
        direction.neg_()
        selected_origin = "lbfgs_history_v1" if pairs else "normalized_gradient_v1"
        if float((gradient * direction).sum()) >= 0:
            pairs.clear(); direction = -gradient
            selected_origin = "gradient_fallback_v1"
    largest = _largest_update_mm(direction)
    if largest > config.max_update_mm:
        direction.mul_(config.max_update_mm / largest)
    return direction, float((gradient * direction).sum()), selected_origin


def _stop_policy_sha256_v1(policy):
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _pending_search_v1(direction, slope, origin, attempted, retry, alpha, eligible, events, policy):
    return {"schema": "displacement_pending_line_search_v1",
            "attempted_step": attempted, "direction": direction, "slope": slope,
            "direction_origin": origin, "next_retry": retry, "next_alpha": alpha,
            "eligible_failed_evaluations": eligible, "events": events,
            "policy_sha256": _stop_policy_sha256_v1(policy)}


def _validated_pending_search_v1(pending, state, gradient, pairs, config, policy):
    from src.stage2.displacement_search_budget_successor_v2 import classify_admissible_failed_trial_sequence_v1
    keys = {"schema", "attempted_step", "direction", "slope", "direction_origin", "next_retry",
            "next_alpha", "eligible_failed_evaluations", "events", "policy_sha256"}
    if (type(pending) is not dict or set(pending) != keys
            or pending.get("schema") != "displacement_pending_line_search_v1"
            or pending.get("policy_sha256") != _stop_policy_sha256_v1(policy)
            or type(pending.get("attempted_step")) is not int
            or pending["attempted_step"] != state["attempted_steps"]
            or state["attempted_steps"] != state["accepted_steps"] + 1):
        raise ValueError("pending line-search schema, policy, or attempted step differs")
    sequence = classify_admissible_failed_trial_sequence_v1(
        pending["events"], attempted_step=pending["attempted_step"], policy=policy, complete=False)
    if (sequence is None or type(pending.get("next_retry")) is not int
            or pending["next_retry"] != sequence["raw_candidate_count"]
            or type(pending.get("next_alpha")) not in (int, float)
            or pending["next_alpha"] != config.backtracking_decay ** pending["next_retry"]
            or pending["next_alpha"] <= 0
            or type(pending.get("eligible_failed_evaluations")) is not int
            or pending["eligible_failed_evaluations"] != sequence["eligible_failed_evaluations"]):
        raise ValueError("pending line-search retry, alpha, or admissible counter differs")
    origin = pending.get("direction_origin")
    if origin not in {"lbfgs_history_v1", "normalized_gradient_v1", "gradient_fallback_v1"}:
        raise ValueError("pending line-search direction origin is unknown")
    expected, slope, actual_origin = _descent_direction_v1(gradient, list(pairs), config, origin=origin)
    direction = pending.get("direction")
    if (not isinstance(direction, torch.Tensor) or direction.shape != gradient.shape
            or direction.dtype != gradient.dtype or not bool(torch.isfinite(direction).all())
            or actual_origin != origin or not torch.equal(direction.to(gradient.device), expected)
            or type(pending.get("slope")) not in (int, float)
            or pending["slope"] != slope or not math.isfinite(slope) or slope >= 0):
        raise ValueError("pending line-search direction or slope differs from retained state")
    return expected, slope, origin


def prepare_legacy_fov_pending_search_resume_v1(state, parameter, config, events, *, policy):
    """Derive a new state from an authenticated closed five-FOV-probe predecessor.

    The caller binds the original source/input/checkpoint/journal identities.
    This function changes no source state or parameter and refuses ambiguous
    legacy empty-history/fallback directions. Call on the original device/dtype.
    """
    from src.stage2.displacement_search_budget_successor_v2 import (
        classify_admissible_failed_trial_sequence_v1, validate_five_failed_trial_policy_v1,
    )
    policy = validate_five_failed_trial_policy_v1(policy)
    _, gradient, pairs = _validated_optimizer_state_v1(
        state, parameter, config, allowed_statuses={"failed_line_search"})
    if (not pairs or state["attempted_steps"] != state["accepted_steps"] + 1
            or state.get("line_search_failure_reason") is not None):
        raise ValueError("legacy pending recovery requires nonempty unambiguous L-BFGS history")
    sequence = classify_admissible_failed_trial_sequence_v1(
        events, attempted_step=state["attempted_steps"], policy=policy, complete=False)
    if (sequence is None or sequence["raw_candidate_count"] != policy["failed_trial_count"]
            or sequence["eligible_failed_evaluations"] != 0):
        raise ValueError("legacy pending recovery requires the exact five finite FOV-only probes")
    direction, slope, origin = _descent_direction_v1(gradient, pairs, config)
    if origin != "lbfgs_history_v1" or not math.isfinite(slope) or slope >= 0:
        raise ValueError("legacy pending direction is ambiguous after history fallback")
    result = deepcopy(state)
    result["status"] = "continuation_required"
    result["pending_search"] = _pending_search_v1(
        direction.detach().to("cpu").clone(), slope, origin, state["attempted_steps"],
        len(events), config.backtracking_decay ** len(events), 0, deepcopy(events), policy)
    result["pending_search_recovery"] = {
        "schema": "displacement_legacy_fov_pending_search_recovery_v1",
        "source_status": state["status"], "source_attempted_steps": state["attempted_steps"],
        "accepted_steps_replayed": 0, "historical_raw_proposals": len(events)}
    return result


def minimize_displacement_controls(
    parameter: torch.nn.Parameter,
    evaluate: Callable[[], tuple[float, torch.Tensor, dict]],
    safety: Callable[[], tuple[bool, dict]],
    config: DisplacementOptimizerConfig,
    *, record: Callable[[dict], None] | None = None,
    resume_state: dict | None = None,
    checkpoint: Callable[[dict], None] | None = None,
    failed_trial_level_stop_policy: dict | None = None,
    direction_projector: Callable[[torch.Tensor], tuple[torch.Tensor, dict]] | None = None,
) -> dict[str, Any]:
    """Safe L-BFGS with physical-mm update cap and exact rollback.

    Budget endpoints, genuine plateau, authorized admissible-rejection stops,
    and hard failures keep distinct statuses. Nonfinite/fatal callback errors
    restore the last accepted controls and propagate.
    """
    if not isinstance(parameter, torch.nn.Parameter) or not bool(torch.isfinite(parameter).all()):
        raise ValueError("finite displacement parameter required")
    if failed_trial_level_stop_policy is not None:
        from src.stage2.displacement_search_budget_successor_v2 import (
            validate_five_failed_trial_policy_v1,
        )
        failed_trial_level_stop_policy = validate_five_failed_trial_policy_v1(
            failed_trial_level_stop_policy)
    if direction_projector is not None:
        if not callable(direction_projector):
            raise TypeError("direction_projector must be callable")
        if failed_trial_level_stop_policy is not None:
            raise ValueError("feasible direction projection cannot persist pending-stop searches")
    started = time.perf_counter()
    theta = parameter.detach().clone()
    pairs: list[tuple[torch.Tensor, torch.Tensor, float]] = []
    events: list[dict] = []
    calls = checks = accepted = stale = attempted = 0
    elapsed_before = 0.0
    last_change = last_step = None
    pending_search = None
    pending_direction = None
    line_search_failure_reason = None
    # An explicit externally pinned level-stop policy controls termination for
    # this invocation even when the immutable native config carries its older
    # gradient/plateau label. Objective and line-search arithmetic stay native.
    plateau_only = (config.convergence_policy == "plateau_required_v2"
                    or failed_trial_level_stop_policy is not None)
    status = "continuation_required" if plateau_only else "completed_budget"
    if resume_state is not None:
        if (direction_projector is not None
                and resume_state.get("pending_search") is not None):
            raise ValueError("feasible direction projection cannot adopt a pending line search")
        theta, gradient, pairs = _validated_resume(resume_state, parameter, config)
        value = resume_state["loss"]; start_value = resume_state["start_loss"]
        diagnostics = resume_state["diagnostics"]
        calls = resume_state["function_evaluations"]; checks = resume_state["safety_evaluations"]
        accepted = resume_state["accepted_steps"]; stale = resume_state["stale_steps"]
        attempted = resume_state["attempted_steps"]; elapsed_before = resume_state["duration_seconds"]
        last_change = resume_state["last_relative_loss_change"]
        last_step = resume_state["last_max_update_mm"]
        if resume_state.get("pending_search") is not None:
            if failed_trial_level_stop_policy is None:
                raise ValueError("pending search requires its explicit admissible-trial stop policy")
            pending_search = deepcopy(resume_state["pending_search"])
            pending_direction = _validated_pending_search_v1(
                pending_search, resume_state, gradient, pairs, config, failed_trial_level_stop_policy)
            events.extend(deepcopy(pending_search["events"]))
        elif failed_trial_level_stop_policy is not None and attempted != accepted:
            raise ValueError("unaccepted attempt requires authenticated pending line-search progress")
        with torch.no_grad(): parameter.copy_(theta)
    safe, initial_safety = safety(); checks += 1
    if not safe:
        raise ValueError(f"initial displacement state is unsafe: {initial_safety}")
    if resume_state is None:
        value, gradient, diagnostics = _checked_evaluation(evaluate, parameter); calls += 1
        start_value = value
    def snapshot(**changes):
        state = {"schema": "displacement_lbfgs_state_v2", "config_contract": _optimizer_config_contract(config),
                 "controls": theta, "gradient": gradient, "pairs": pairs,
                 "loss": value, "start_loss": start_value, "diagnostics": diagnostics,
                 "accepted_steps": accepted, "stale_steps": stale, "attempted_steps": attempted,
                 "function_evaluations": calls, "safety_evaluations": checks,
                 "duration_seconds": elapsed_before + time.perf_counter() - started,
                 "last_relative_loss_change": last_change, "last_max_update_mm": last_step,
                 "status": status}
        state.update(changes)
        state["controls"] = state["controls"].detach().to("cpu").clone()
        state["gradient"] = state["gradient"].detach().to("cpu").clone()
        state["pairs"] = [{"s": s.detach().to("cpu").clone(), "y": y.detach().to("cpu").clone(), "rho": rho}
                          for s, y, rho in state["pairs"]]
        if pending_search is not None:
            state["pending_search"] = deepcopy(pending_search)
            state["pending_search"]["direction"] = pending_search["direction"].detach().to("cpu").clone()
        if line_search_failure_reason is not None:
            state["line_search_failure_reason"] = line_search_failure_reason
        return state
    try:
        if checkpoint: checkpoint(snapshot(status="running"))
        for step in range(config.max_steps):
            direction_feasibility = None
            if pending_search is None:
                attempted += 1
                direction, slope, direction_origin = _descent_direction_v1(gradient, pairs, config)
                if direction_projector is not None:
                    def apply_projector(candidate):
                        projected = direction_projector(candidate)
                        if (type(projected) is not tuple or len(projected) != 2
                                or not isinstance(projected[0], torch.Tensor)
                                or type(projected[1]) is not dict):
                            raise ValueError("direction projector returned an invalid result")
                        result, report = projected
                        if (result.shape != parameter.shape or result.dtype != parameter.dtype
                                or result.device != parameter.device
                                or not bool(torch.isfinite(result).all())):
                            raise ValueError("projected direction differs from optimizer controls")
                        result = result.detach().clone()
                        largest = _largest_update_mm(result)
                        if largest > config.max_update_mm:
                            result.mul_(config.max_update_mm / largest)
                        return result, report

                    direction, direction_feasibility = apply_projector(direction)
                    slope = float((gradient * direction).sum())
                    if slope >= 0 or not math.isfinite(slope):
                        pairs.clear()
                        direction = -gradient.detach().clone()
                        largest = _largest_update_mm(direction)
                        if largest > config.max_update_mm:
                            direction.mul_(config.max_update_mm / largest)
                        direction, direction_feasibility = apply_projector(direction)
                        slope = float((gradient * direction).sum())
                        direction_origin = "gradient_fallback_v1"
                alpha = 1.0; retry = eligible = 0
                attempted_events = []
            else:
                direction, slope, direction_origin = pending_direction
                alpha = pending_search["next_alpha"]
                retry = pending_search["next_retry"]
                eligible = pending_search["eligible_failed_evaluations"]
                attempted_events = deepcopy(pending_search["events"])
                pending_direction = None
            if slope >= 0 or not math.isfinite(slope):
                if not plateau_only and accepted >= config.min_steps and float(gradient.abs().max()) <= config.gradient_tolerance:
                    status = "converged_gradient"; break
                status = "failed_no_descent_direction"; break
            proposal_accepted = False; hard_failure = False
            if failed_trial_level_stop_policy is not None:
                pending_search = _pending_search_v1(direction, slope, direction_origin, attempted,
                    retry, alpha, eligible, attempted_events, failed_trial_level_stop_policy)
                if checkpoint: checkpoint(snapshot(status="running"))
            while failed_trial_level_stop_policy is not None or retry < config.max_retries + 1:
                with torch.no_grad(): parameter.copy_(theta + direction * alpha)
                if (failed_trial_level_stop_policy is not None
                        and not bool(torch.isfinite(parameter).all())):
                    raise FloatingPointError("nonfinite displacement line-search proposal")
                safe, safety_report = safety(); checks += 1
                event = {"step": attempted, "retry": retry, "alpha": alpha,
                         "safe": bool(safe), "safety": safety_report,
                         "objective_evaluated": False}
                if direction_feasibility is not None:
                    event["direction_feasibility"] = dict(direction_feasibility)
                if safe:
                    candidate_value, candidate_gradient, candidate_diag = _checked_evaluation(evaluate, parameter)
                    calls += 1
                    event["objective_evaluated"] = True
                    event["candidate_diagnostics"] = _compact_candidate_diagnostics(candidate_diag)
                    event["loss"] = candidate_value
                    proposal_accepted = candidate_value <= value + config.armijo * alpha * slope
                    event["armijo_pass"] = proposal_accepted
                event["accepted"] = proposal_accepted
                events.append(event)
                attempted_events.append(event)
                if record: record(event)
                if proposal_accepted: break
                if failed_trial_level_stop_policy is not None:
                    from src.stage2.displacement_search_budget_successor_v2 import finite_fov_rejected_proposal_v1
                    if safe:
                        eligible += 1
                    elif not finite_fov_rejected_proposal_v1(event):
                        hard_failure = True
                        line_search_failure_reason = "hard_candidate_safety_failure"
                        break
                    elif torch.equal(parameter.detach(), theta):
                        hard_failure = True
                        line_search_failure_reason = "restored_state_safety_inconsistency"
                        break
                retry += 1
                alpha *= config.backtracking_decay
                if failed_trial_level_stop_policy is not None:
                    if eligible == failed_trial_level_stop_policy["failed_trial_count"]:
                        break
                    if alpha == 0.0:
                        hard_failure = True
                        line_search_failure_reason = "line_search_step_underflow"
                        break
                    pending_search = _pending_search_v1(direction, slope, direction_origin, attempted,
                        retry, alpha, eligible, attempted_events, failed_trial_level_stop_policy)
                    if checkpoint: checkpoint(snapshot(status="running"))
            pending_search = None
            if not proposal_accepted:
                with torch.no_grad(): parameter.copy_(theta)
                if failed_trial_level_stop_policy is not None:
                    from src.stage2.displacement_search_budget_successor_v2 import classify_admissible_failed_trial_sequence_v1
                    sequence = classify_admissible_failed_trial_sequence_v1(
                        attempted_events, attempted_step=attempted,
                        policy=failed_trial_level_stop_policy, complete=True)
                    status = (failed_trial_level_stop_policy["terminal_status"]
                              if not hard_failure and sequence is not None else "failed_line_search")
                else:
                    status = "failed_line_search"
                break
            new_theta = parameter.detach().clone()
            s = new_theta - theta; y = candidate_gradient - gradient
            curvature = float((s * y).sum())
            if curvature > 1e-10 * max(float(torch.linalg.vector_norm(s)) * float(torch.linalg.vector_norm(y)), 1e-30):
                pairs.append((s, y, 1.0 / curvature))
                if len(pairs) > config.history_size: pairs.pop(0)
            change = abs(value - candidate_value) / max(abs(value), abs(candidate_value), 1e-12)
            step_max = _largest_update_mm(s)
            next_stale = stale + 1 if change <= config.relative_loss_tolerance and step_max <= config.step_tolerance_mm else 0
            if checkpoint:
                checkpoint(snapshot(controls=new_theta, loss=candidate_value, gradient=candidate_gradient,
                    diagnostics=candidate_diag, pairs=pairs, accepted_steps=accepted + 1,
                    stale_steps=next_stale, last_relative_loss_change=change,
                    last_max_update_mm=step_max, status="running"))
            theta, value, gradient, diagnostics = new_theta, candidate_value, candidate_gradient, candidate_diag
            stale = next_stale; last_change = change; last_step = step_max
            accepted += 1
            if accepted >= config.min_steps:
                if not plateau_only and float(gradient.abs().max()) <= config.gradient_tolerance:
                    status = "converged_gradient"; break
                if stale >= config.patience:
                    status = "converged_loss_and_step"; break
    except BaseException:
        with torch.no_grad(): parameter.copy_(theta)
        raise
    final_state = snapshot()
    if checkpoint: checkpoint(final_state)
    result = {"status": status, "accepted_steps": accepted, "function_evaluations": calls,
            "gradient_evaluations": calls, "safety_evaluations": checks,
            "start_loss": start_value, "end_loss": value,
            "gradient_max": float(gradient.abs().max()), "diagnostics": diagnostics,
            "duration_seconds": elapsed_before + time.perf_counter() - started, "events": events,
            "optimizer_state": final_state,
            "plateau": {"consecutive_accepted": stale, "relative_loss_change": last_change,
                        "max_update_mm": last_step}}
    if line_search_failure_reason is not None:
        result["line_search_failure_reason"] = line_search_failure_reason
    return result
