"""Optimizer-only retry successor and truthful coarse-stall classification.

Physical inputs/runtime retain the original native-config identity. The caller
loads the original checkpoint with the checkpoint-v2 loader under its usual
resource guard; this module validates pinned predecessor/source-transition
metadata and returns a continuation state. It does not evaluate, optimize, or
write a checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import sys
from typing import Any, Mapping


POLICY_SCHEMA_V1 = "displacement_line_search_successor_policy_v1"
REQUEST_SCHEMA_V2 = "displacement_failed_line_search_recovery_request_v2"
SOURCE_TRANSITION_SCHEMA_V1 = "displacement_checkpoint_source_transition_v1"
SOURCE_TRANSITION_SCHEMA_V2 = "displacement_checkpoint_source_transition_v2"
SUCCESSOR_SCHEMA_V2 = "displacement_optimizer_only_failed_line_search_successor_v2"
SUCCESSOR_STATUS_V1 = "PREPARED_NOT_EXECUTED"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_POLICY_KEYS = {
    "schema", "source_native_config_sha256", "source_optimizer_contract_sha256",
    "source_max_retries", "successor_max_retries", "backtracking_decay",
    "coarse_stall_factors", "terminal_factor", "coarse_stall_requires_all_candidates_safe",
    "coarse_stall_requires_restored_state_safety_recheck", "terminal_failure_status",
    "optimizer_field", "completion_rule",
}
_TRANSITION_KEYS = {
    "schema", "status", "source_run_id", "from_source_closure_sha256",
    "to_source_closure_sha256", "from_source_pin_map", "to_source_pin_map",
    "changed_paths", "from_case_input_identity", "to_case_input_identity",
}
_TRANSITION_V2_KEYS = _TRANSITION_KEYS | {
    "from_repo_root", "from_head", "to_repo_root", "to_head",
}
_ALLOWED_SOURCE_DELTA_V1 = {
    "tools/parameterized_displacement_v1/case_runner_v3.py",
    "src/stage2/displacement_search_budget_successor_v2.py",
    "src/stage2/displacement_checkpoint_diagnostic_v1.py",
}
_REQUIRED_SUCCESSOR_SOURCES_V1 = set(_ALLOWED_SOURCE_DELTA_V1)
_ALLOWED_SOURCE_DELTA_V2 = _ALLOWED_SOURCE_DELTA_V1 | {
    "tools/parameterized_displacement_v1/case_cloud_task_v1.py",
    "tools/parameterized_displacement_v1/case_cloud_profile_postroute_v1.py",
    "tests/pipeline/test_case_displacement_cloud_resource_v1.py",
    "src/pipeline/case_displacement_runtime_v4.py",
    "src/pipeline/case_displacement_runtime_cloud_v1.py",
}
_REQUIRED_SUCCESSOR_SOURCES_V2 = {
    "tools/parameterized_displacement_v1/case_runner_v3.py",
    "tools/parameterized_displacement_v1/case_cloud_task_v1.py",
    "src/pipeline/case_displacement_runtime_v4.py",
    "src/pipeline/case_displacement_runtime_cloud_v1.py",
    "src/stage2/displacement_search_budget_successor_v2.py",
    "src/stage2/displacement_checkpoint_diagnostic_v1.py",
}
_COLD_RETRY_ONLY_SOURCE_DELTA_V1 = {
    "tools/parameterized_displacement_v1/case_runner_v3.py",
    "src/stage2/displacement_search_budget_successor_v2.py",
    "src/pipeline/case_displacement_runtime_v4.py",
}
_FIVE_FAILED_TRIAL_SOURCE_DELTA_V1 = _COLD_RETRY_ONLY_SOURCE_DELTA_V1 | {
    "src/pipeline/case_displacement_cold_admission_v1.py",
    "src/stage2/displacement_checkpoint_v2.py",
    "src/stage2/displacement_optimizer.py",
    "src/pipeline/case_displacement_cloud_cold_result_v1.py",
    "tests/pipeline/test_case_displacement_cloud_cold_result_v1.py",
    "tests/unit/pipeline/test_case_displacement_cold_admission_v1.py",
    "tests/unit/pipeline/test_case_runner_v3_recipe_dispatch.py",
    "configs/stage2/parameterized_displacement/five_failed_trial_level_stop_v1.json",
}
_POSTROUTE_SOURCE_DELTA_V1 = {
    "src/stage2/displacement_search_budget_successor_v2.py",
    "tools/parameterized_displacement_v1/case_cloud_task_v1.py",
    "tools/parameterized_displacement_v1/case_runner_v3.py",
    "tools/parameterized_displacement_v1/case_cloud_profile_postroute_v1.py",
}
_POSTROUTE_SAMPLER_REFERENCE_DELTA_V1 = _POSTROUTE_SOURCE_DELTA_V1 | {
    "tools/parameterized_displacement_v1/case_numerical_qualification_v2.py",
}
_POSTROUTE_PREPARATION_SAMPLER_REFERENCE_DELTA_V1 = _REQUIRED_SUCCESSOR_SOURCES_V2 | {
    "tools/parameterized_displacement_v1/case_cloud_profile_postroute_v1.py",
    "tools/parameterized_displacement_v1/case_numerical_qualification_v2.py",
}
_PREDECESSOR_SOURCES_V2 = {
    "tools/parameterized_displacement_v1/case_runner_v3.py",
    "tools/parameterized_displacement_v1/case_cloud_task_v1.py",
    "src/pipeline/case_displacement_runtime_v4.py",
    "src/pipeline/case_displacement_runtime_cloud_v1.py",
}
_CASE_INPUT_KEYS = {
    "case_id", "subject_id", "input_identity_sha256", "source_closure_sha256",
    "native_config_sha256", "stage2_config_sha256", "frozen_stage1_recipe_sha256",
    "native_c1_support_binding_sha256", "source_zero_proof_sha256",
}
_CHECKPOINT_DIAGNOSTIC_MODULE = "_p022_checkpoint_diagnostic_core_for_successor_v2"
_SEAL = object()
_SOURCE_TRANSITION_SEAL = object()


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _strict_json_object_pairs_hook_v1(label: str):
    """Reject duplicate keys consistently for pinned JSON and journal rows."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate JSON keys")
            result[key] = value
        return result
    return unique


def _valid_sha(value: Any, label: str) -> None:
    _need(type(value) is str and _DIGEST.fullmatch(value) is not None,
          f"{label} must be a lowercase SHA-256")


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("line-search successor metadata is not finite JSON") from exc


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _source_map_sha256(value: Mapping[str, str]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _no_reparse(path: Path, label: str) -> None:
    current = Path(os.path.abspath(path))
    while True:
        try:
            info = current.lstat()
        except FileNotFoundError:
            info = None
        if info is not None and (current.is_symlink()
                or getattr(info, "st_file_attributes", 0) & 0x400):
            raise ValueError(f"{label} contains a link/reparse component")
        if current == current.parent:
            return
        current = current.parent


def _pin_metadata_file_v1(path: str | Path, *, max_bytes: int) -> dict[str, Any]:
    """Hash one bounded metadata file after rejecting reparse-path components."""
    _need(type(max_bytes) is int and max_bytes >= 0,
          "metadata file byte limit must be a nonnegative integer")
    raw = Path(path)
    _no_reparse(raw, "metadata file")
    resolved = raw.resolve(strict=True)
    initial_size = resolved.stat().st_size
    _need(initial_size <= max_bytes,
          "metadata file exceeds its configured byte bound")
    digest = hashlib.sha256()
    total = 0
    with resolved.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            total += len(block)
            _need(total <= max_bytes, "metadata file exceeds its configured byte bound")
            digest.update(block)
    _need(total == initial_size and resolved.stat().st_size == initial_size,
          "metadata file changed while it was pinned")
    return {"path": str(resolved), "sha256": digest.hexdigest(), "size_bytes": total}


def _read_pinned_json(ref: Mapping[str, Any], trusted_root: str | Path,
                      label: str) -> dict[str, Any]:
    _need(type(ref) is dict and set(ref) == {"path", "sha256", "size_bytes"},
          f"{label} pin fields differ")
    _valid_sha(ref.get("sha256"), f"{label} SHA")
    _need(type(ref.get("path")) is str and Path(ref["path"]).is_absolute()
          and type(ref.get("size_bytes")) is int and ref["size_bytes"] > 0,
          f"{label} pin is malformed")
    root_raw = Path(trusted_root)
    _no_reparse(root_raw, f"{label} trusted root")
    root = root_raw.resolve(strict=True)
    raw = Path(ref["path"])
    _no_reparse(raw, label)
    path = raw.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escaped its trusted root") from exc
    payload = path.read_bytes()
    _need(len(payload) == ref["size_bytes"]
          and hashlib.sha256(payload).hexdigest() == ref["sha256"],
          f"{label} bytes differ from pin")
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_json_object_pairs_hook_v1(label),
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is unreadable JSON") from exc
    _need(type(value) is dict, f"{label} must be a JSON object")
    return value


def load_search_successor_policy_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path,
    physical_native_config_sha256: str, original_optimizer_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the independent retry policy without replacing native config."""
    _valid_sha(physical_native_config_sha256, "physical native config SHA")
    policy = _read_pinned_json(ref, trusted_root, "line-search successor policy")
    _need(set(policy) == _POLICY_KEYS and policy.get("schema") == POLICY_SCHEMA_V1,
          "line-search successor policy schema/fields differ")
    _need(policy.get("source_native_config_sha256") == physical_native_config_sha256,
          "line-search policy physical native config pin differs")
    _valid_sha(policy.get("source_optimizer_contract_sha256"),
               "line-search policy optimizer contract SHA")
    _need(policy["source_optimizer_contract_sha256"] == _canonical_sha256(dict(original_optimizer_contract)),
          "line-search policy optimizer contract differs")
    _need(type(original_optimizer_contract) is dict
          and original_optimizer_contract.get("max_retries_per_step") == 5
          and type(original_optimizer_contract.get("max_retries_per_step")) is int,
          "original optimizer contract does not have retry budget 5")
    _need(policy.get("source_max_retries") == 5 and type(policy.get("source_max_retries")) is int
          and policy.get("successor_max_retries") == 10
          and type(policy.get("successor_max_retries")) is int
          and policy.get("backtracking_decay") == 0.5
          and type(policy.get("backtracking_decay")) in (int, float)
          and policy.get("optimizer_field") == "max_retries_per_step"
          and policy.get("coarse_stall_factors") == [4, 2]
          and policy.get("terminal_factor") == 1
          and policy.get("coarse_stall_requires_all_candidates_safe") is True
          and policy.get("coarse_stall_requires_restored_state_safety_recheck") is True
          and policy.get("terminal_failure_status") == "failed_line_search"
          and policy.get("completion_rule") == "factor1_converged_only",
          "line-search successor policy does not match the approved retry/stall scope")
    return policy


def validate_cold_retry_only_plan_v1(
    plan: Mapping[str, Any], *, route_case_id: str, route_subject_id: str,
) -> dict[str, Any] | None:
    raise ValueError("Historical displacement recovery authorization is unavailable in the public release")


def optimizer_retry_limit_for_level_v1(
    *, native_limit: int, successor_limit: int | None, factor: int,
    cold_retry_only: bool,
) -> int:
    """Apply the authorized 5→10 retry change only to the saved F4 level."""
    if type(native_limit) is not int or native_limit <= 0 or type(factor) is not int:
        raise ValueError("optimizer retry route requires exact integer limits/factor")
    if cold_retry_only:
        if type(successor_limit) is not int or successor_limit != 10:
            raise ValueError("cold retry-only route requires the authenticated ten-retry policy")
        return successor_limit if factor == 4 else native_limit
    if successor_limit is None:
        return native_limit
    if type(successor_limit) is not int or successor_limit <= 0:
        raise ValueError("successor retry limit is malformed")
    return successor_limit


def coarse_stall_policy_for_route_v1(
    recovery_policy: Mapping[str, Any] | None, *, cold_retry_only: bool,
) -> Mapping[str, Any] | None:
    """Never turn a failed retry-only level into coarse-level advancement."""
    return None if cold_retry_only else recovery_policy


def validate_cold_retry_only_optimizer_config_v1(config: Mapping[str, Any]) -> None:
    """Require the preserved plateau-at-every-factor source configuration."""
    optimizer = config.get("optimization") if type(config) is dict else None
    _need(type(optimizer) is dict
          and optimizer.get("level_factors") == [4, 2, 1]
          and optimizer.get("max_retries_per_step") == 5
          and type(optimizer.get("max_retries_per_step")) is int
          and optimizer.get("convergence_policy") == "plateau_required_v2"
          and optimizer.get("budget_exhaustion") == "continue_same_level_from_full_optimizer_state"
          and optimizer.get("checkpoint_state") == "exact_lbfgs_controls_gradient_v2"
          and optimizer.get("gradient_termination") == "diagnostic_only"
          and optimizer.get("completion") == "all_levels_converged_loss_and_step",
          "cold retry-only route requires the unchanged plateau_required_v2 4/2/1 configuration")


def validate_five_failed_trial_optimizer_config_v1(
    config: Mapping[str, Any], policy: Mapping[str, Any],
) -> None:
    """Check optimizer mechanics while leaving native convergence config truthful.

    The externally pinned stop policy overrides native convergence and retry
    termination fields only. It does not rewrite the objective or optimizer
    config recorded in the source YAML/checkpoint.
    """
    optimizer = config.get("optimization") if type(config) is dict else None
    checked = validate_five_failed_trial_policy_v1(policy)
    _need(type(optimizer) is dict
          and optimizer.get("level_factors") == [4, 2, 1]
          and type(optimizer.get("max_retries_per_step")) is int
          and optimizer.get("max_retries_per_step") >= 0
          and optimizer.get("backtracking_decay") == checked["backtracking_decay"]
          and optimizer.get("checkpoint_state") == "exact_lbfgs_controls_gradient_v2"
          and optimizer.get("convergence_policy") in {"gradient_or_plateau_v1", "plateau_required_v2"},
          "five-failed-trial policy requires the existing 4/2/1 optimizer and exact checkpoint mechanics")


def verify_source_checkpoint_pin_v1(ref: Mapping[str, Any], *, trusted_root: str | Path) -> Path:
    """Check the closed checkpoint pin/root before the original loader reopens it."""
    _need(type(ref) is dict and set(ref) == {"path", "sha256", "size_bytes"}
          and type(ref.get("path")) is str and Path(ref["path"]).is_absolute()
          and type(ref.get("size_bytes")) is int and ref["size_bytes"] > 0,
          "failed checkpoint pin is malformed")
    _valid_sha(ref.get("sha256"), "failed checkpoint SHA")
    root_raw, source_raw = Path(trusted_root), Path(ref["path"])
    _no_reparse(root_raw, "failed checkpoint trusted root")
    _no_reparse(source_raw, "failed checkpoint")
    root, source = root_raw.resolve(strict=True), source_raw.resolve(strict=True)
    try:
        source.relative_to(root)
    except ValueError as exc:
        raise ValueError("failed checkpoint escaped its trusted root") from exc
    _need(source.is_file() and source.stat().st_size == ref["size_bytes"],
          "failed checkpoint size/type differs from pin")
    return source


def _valid_source_pin_map(value: Any, label: str) -> dict[str, str]:
    _need(type(value) is dict and bool(value), f"{label} must be a nonempty source pin map")
    result = {}
    for relative, digest in value.items():
        _need(type(relative) is str and relative and "\\" not in relative,
              f"{label} path must be a normalized repository-relative POSIX path")
        pure = PurePosixPath(relative)
        _need(not pure.is_absolute() and pure.as_posix() == relative
              and all(part not in ("", ".", "..") for part in pure.parts),
              f"{label} path escapes its source root")
        _valid_sha(digest, f"{label} pin for {relative}")
        result[relative] = digest
    return dict(sorted(result.items()))


def load_source_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any],
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Authenticate the narrow code-only closure transition for this recovery."""
    transition = _read_pinned_json(ref, trusted_root, "checkpoint source transition")
    _need(set(transition) == _TRANSITION_KEYS
          and transition.get("schema") == SOURCE_TRANSITION_SCHEMA_V1
          and transition.get("status") == "CLOSED_PREDECESSOR_AND_SOURCE_MAPS_VERIFIED"
          and transition.get("source_run_id") == source_run_id,
          "checkpoint source transition schema/predecessor differs")
    old_map = _valid_source_pin_map(transition.get("from_source_pin_map"), "predecessor source map")
    new_map = _valid_source_pin_map(transition.get("to_source_pin_map"), "successor source map")
    current_map = _valid_source_pin_map(dict(current_source_pin_manifest), "prepared runtime source map")
    _need(old_map != new_map and new_map == current_map,
          "source transition maps do not match the current prepared runtime")
    _need(_REQUIRED_SUCCESSOR_SOURCES_V1 <= set(new_map)
          and "tools/parameterized_displacement_v1/case_runner_v3.py" in old_map
          and old_map["tools/parameterized_displacement_v1/case_runner_v3.py"]
          != new_map["tools/parameterized_displacement_v1/case_runner_v3.py"],
          "source transition omits the pinned runner or imported successor validators")
    old_closure, new_closure = _source_map_sha256(old_map), _source_map_sha256(new_map)
    _need(transition.get("from_source_closure_sha256") == old_closure
          and transition.get("to_source_closure_sha256") == new_closure
          and new_closure == successor_identity.get("source_closure_sha256"),
          "source transition closure hashes do not bind both source maps/checkpoints")
    changed = sorted(path for path in set(old_map) | set(new_map) if old_map.get(path) != new_map.get(path))
    required_changes = _REQUIRED_SUCCESSOR_SOURCES_V1
    _need(type(transition.get("changed_paths")) is list
          and transition["changed_paths"] == changed and bool(changed)
          and set(changed) <= _ALLOWED_SOURCE_DELTA_V1
          and required_changes <= set(changed),
          "source transition changed paths exceed the explicit recovery-source allowlist")
    old_case = transition.get("from_case_input_identity")
    new_case = transition.get("to_case_input_identity")
    _need(type(old_case) is dict and set(old_case) == _CASE_INPUT_KEYS
          and type(new_case) is dict and set(new_case) == _CASE_INPUT_KEYS
          and type(successor_identity) is dict
          and type(current_case_input_identity) is dict
          and dict(current_case_input_identity) == new_case,
          "source transition case-input identities differ from actual runtime")
    _need(old_case.get("case_id") == new_case.get("case_id") == successor_identity.get("case_id")
          and old_case.get("subject_id") == new_case.get("subject_id"),
          "source transition case/subject identity differs")
    for key in _CASE_INPUT_KEYS - {"input_identity_sha256", "source_closure_sha256"}:
        _need(old_case.get(key) == new_case.get(key),
              f"source transition changed physical case-input binding: {key}")
    _need(old_case["source_closure_sha256"] == old_closure
          and new_case["input_identity_sha256"] == successor_identity["case_input_identity_sha256"]
          and new_case["source_closure_sha256"] == new_closure
          and old_case["native_config_sha256"] == new_case["native_config_sha256"]
          == successor_identity["native_config_sha256"]
          and old_case["stage2_config_sha256"] == new_case["stage2_config_sha256"]
          == successor_identity["stage2_config_sha256"],
          "source transition case-input/config identities do not bind checkpoint/runtime")
    if source_identity is not None:
        _need(type(source_identity) is dict and set(source_identity) == set(successor_identity)
              and source_identity.get("source_closure_sha256") == old_closure
              and source_identity.get("case_input_identity_sha256") == old_case["input_identity_sha256"]
              and source_identity.get("native_config_sha256") == successor_identity.get("native_config_sha256")
              and all(source_identity[key] == successor_identity[key] for key in source_identity
                      if key not in {"source_closure_sha256", "case_input_identity_sha256", "optimizer_contract"}),
              "source transition does not bind the original checkpoint identity")
    return {
        "schema": SOURCE_TRANSITION_SCHEMA_V1,
        "source_transition_ref": dict(ref),
        "source_run_id": source_run_id,
        "from_source_closure_sha256": old_closure,
        "to_source_closure_sha256": new_closure,
        "changed_paths": changed,
        "from_case_input_identity": dict(old_case),
        "to_case_input_identity": dict(new_case),
        "unchanged_source_file_count": sum(old_map[path] == new_map[path]
                                            for path in set(old_map) & set(new_map)),
    }


def _canonical_linux_root(value: Any, label: str) -> str:
    _need(type(value) is str and value.startswith("/") and value != "/" and "\\" not in value,
          f"{label} must be an absolute Linux root")
    pure = PurePosixPath(value)
    _need(str(pure) == value and all(part not in (".", "..") for part in pure.parts),
          f"{label} is not canonical")
    return value


def _valid_git_head(value: Any, label: str) -> str:
    _need(type(value) is str and len(value) == 40
          and all(character in "0123456789abcdef" for character in value),
          f"{label} must be a lowercase Git commit")
    return value


def _load_source_transition_v2_scoped(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
    allowed_changed_paths: set[str], required_changed_paths: set[str],
    required_current_sources: set[str],
) -> VerifiedSourceTransitionV2:
    """Validate one explicit source-transition delta scope against two exact maps."""
    transition = _read_pinned_json(ref, trusted_root, "checkpoint source transition v2")
    _need(set(transition) == _TRANSITION_V2_KEYS
          and transition.get("schema") == SOURCE_TRANSITION_SCHEMA_V2
          and transition.get("status") == "CLOSED_PREDECESSOR_AND_SOURCE_MAPS_VERIFIED"
          and transition.get("source_run_id") == source_run_id,
          "checkpoint source transition v2 schema/predecessor differs")
    from_root = _canonical_linux_root(transition.get("from_repo_root"), "predecessor repository root")
    to_root = _canonical_linux_root(transition.get("to_repo_root"), "current repository root")
    from_head = _valid_git_head(transition.get("from_head"), "predecessor HEAD")
    to_head = _valid_git_head(transition.get("to_head"), "current HEAD")
    _need(to_root == _canonical_linux_root(current_repo_root, "plan repository root")
          and to_head == _valid_git_head(current_head, "plan source HEAD"),
          "source transition target root/HEAD differs from the authenticated execution plan")
    old_map = _valid_source_pin_map(transition.get("from_source_pin_map"), "predecessor source map")
    new_map = _valid_source_pin_map(transition.get("to_source_pin_map"), "current source map")
    current_map = _valid_source_pin_map(dict(current_source_pin_manifest), "prepared runtime source map")
    _need(old_map != new_map and new_map == current_map,
          "source transition maps do not match the current prepared runtime")
    _need(_PREDECESSOR_SOURCES_V2 <= set(old_map)
          and required_current_sources <= set(new_map)
          and "tools/parameterized_displacement_v1/case_runner_v3.py" in old_map
          and old_map["tools/parameterized_displacement_v1/case_runner_v3.py"]
          != new_map["tools/parameterized_displacement_v1/case_runner_v3.py"],
          "source transition omits the pinned runner or imported successor validators")
    old_closure, new_closure = _source_map_sha256(old_map), _source_map_sha256(new_map)
    _need(transition.get("from_source_closure_sha256") == old_closure
          and transition.get("to_source_closure_sha256") == new_closure,
          "source transition closure does not match its exact maps")
    changed = sorted(path for path in set(old_map) | set(new_map)
                     if old_map.get(path) != new_map.get(path))
    _need(type(transition.get("changed_paths")) is list
          and transition["changed_paths"] == changed
          and set(changed) <= allowed_changed_paths
          and required_changed_paths <= set(changed),
          "source transition changed paths exceed the explicit recovery-source allowlist")
    old_case = transition.get("from_case_input_identity")
    new_case = transition.get("to_case_input_identity")
    _need(type(old_case) is dict and set(old_case) == _CASE_INPUT_KEYS
          and type(new_case) is dict and set(new_case) == _CASE_INPUT_KEYS,
          "source transition case-input identity fields differ")
    _need(old_case.get("source_closure_sha256") == old_closure
          and new_case.get("source_closure_sha256") == new_closure
          and old_case.get("case_id") == new_case.get("case_id")
          and old_case.get("subject_id") == new_case.get("subject_id"),
          "source transition case/source identity differs")
    for key in _CASE_INPUT_KEYS - {"input_identity_sha256", "source_closure_sha256"}:
        _need(old_case.get(key) == new_case.get(key),
              f"source transition changed retained preparation input: {key}")
    current_case = dict(current_case_input_identity)
    if set(current_case) == _CASE_INPUT_KEYS:
        _need(current_case == new_case,
              "source transition target case identity differs from the prepared runtime")
    else:
        expected_binding_keys = {
            "schema", "status", "case_id", "subject_id", "source_closure_sha256",
            "native_config_sha256", "stage2_config_sha256", "frozen_stage1_recipe_sha256",
        }
        _need(set(current_case) == expected_binding_keys
              and current_case.get("schema") == "code4_cloud_case_input_binding_v1"
              and current_case.get("status") == "METADATA_BOUND_RUNTIME_DERIVATION_REQUIRED"
              and (all(current_case[key] == old_case[key] for key in (
                  "case_id", "subject_id", "source_closure_sha256", "native_config_sha256",
                  "stage2_config_sha256", "frozen_stage1_recipe_sha256"))
                   or all(current_case[key] == new_case[key] for key in (
                       "case_id", "subject_id", "source_closure_sha256", "native_config_sha256",
                       "stage2_config_sha256", "frozen_stage1_recipe_sha256"))),
              "source transition metadata binding differs from predecessor recipe or current plan")
    if successor_identity is not None:
        _need(type(successor_identity) is dict
              and successor_identity.get("source_closure_sha256") == new_closure
              and successor_identity.get("case_input_identity_sha256") == new_case["input_identity_sha256"]
              and successor_identity.get("native_config_sha256") == new_case["native_config_sha256"]
              and successor_identity.get("stage2_config_sha256") == new_case["stage2_config_sha256"],
              "source transition target identity differs from the successor checkpoint")
    if source_identity is not None:
        _need(type(source_identity) is dict
              and source_identity.get("source_closure_sha256") == old_closure
              and source_identity.get("case_input_identity_sha256") == old_case["input_identity_sha256"]
              and source_identity.get("native_config_sha256") == old_case["native_config_sha256"]
              and source_identity.get("stage2_config_sha256") == old_case["stage2_config_sha256"],
              "source transition does not bind the original checkpoint identity")
    public = {
        **transition,
        "source_transition_ref": dict(ref),
        "changed_paths": changed,
        "from_source_pin_map": old_map,
        "to_source_pin_map": new_map,
    }
    return VerifiedSourceTransitionV2(
        _record_json=json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False),
        _seal=_SOURCE_TRANSITION_SEAL,
    )


def load_source_transition_v2(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind optimizer continuation to its unchanged, strict six-source delta."""
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=source_identity, successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=_ALLOWED_SOURCE_DELTA_V2,
        required_changed_paths=_REQUIRED_SUCCESSOR_SOURCES_V2,
        required_current_sources=_REQUIRED_SUCCESSOR_SOURCES_V2,
    )


def load_cold_retry_only_source_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind retry-only continuation to its exact source/runtime metadata successor.

    The predecessor is already the admitted cold runtime. This narrow route
    allows only the runner, its existing successor helper, and the runtime's
    explicit predecessor-admission bridge to change. The ordinary profile
    recovery loader retains its six-file delta contract.
    """
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=source_identity, successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=set(_COLD_RETRY_ONLY_SOURCE_DELTA_V1),
        required_changed_paths=set(_COLD_RETRY_ONLY_SOURCE_DELTA_V1),
        required_current_sources=_REQUIRED_SUCCESSOR_SOURCES_V2,
    )


def load_five_failed_trial_source_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind a saved coarse-level handoff to this exact generic policy successor."""
    scoped = set(_FIVE_FAILED_TRIAL_SOURCE_DELTA_V1)
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=None, successor_identity=None,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=scoped, required_changed_paths=scoped,
        required_current_sources=_REQUIRED_SUCCESSOR_SOURCES_V2,
    )


def validate_cold_retry_only_preparation_binding_v1(
    *, preparation_source_root: str, preparation_source_head: str,
    preparation_source_closure_sha256: str,
    preparation_source_pin_map: Mapping[str, str], source_transition: Any,
) -> None:
    """Require the sealed recipe-preparation map to be the exact retry predecessor map."""
    transition = require_verified_source_transition_v2(source_transition)
    record = transition.public_record
    if (preparation_source_root != transition.from_repo_root
            or preparation_source_head != transition.from_head
            or preparation_source_closure_sha256 != record.get("from_source_closure_sha256")
            or dict(preparation_source_pin_map) != transition.from_source_pin_map):
        raise ValueError("sealed cold preparation source map differs from the retry predecessor map")


def validate_cold_retry_only_admission_transition_v1(
    *, admission_identity: Mapping[str, Any], preparation_source: Mapping[str, Any],
    current_identity: Mapping[str, Any], source_transition_public_record: Mapping[str, Any],
    current_preparation_source_root: str,
    current_preparation_source_closure_sha256: str,
    fixed_c2_geometry: Mapping[str, Any],
    source_delta: Any = None,
) -> None:
    """Bind an unchanged sealed cold admission to this exact retry source successor.

    The admission remains the original predecessor record. This check does not
    rewrite or reissue it; it proves that its source/input/config/geometry
    identities are exactly the predecessor side of the already validated
    three-file retry transition and that the opened runtime is its target.
    """
    record = dict(source_transition_public_record)
    expected_record_keys = (_TRANSITION_V2_KEYS - {
        "from_source_pin_map", "to_source_pin_map",
    }) | {"source_transition_ref"}
    admitted_fields = {
        "case_id", "subject_id", "input_identity_sha256", "source_closure_sha256",
        "frozen_stage1_recipe_sha256", "native_config_sha256", "stage2_config_sha256",
    }
    admission_keys = admitted_fields | {
        "fixed_c2_geometry", "fixed_c2_geometry_sha256", "source_frame_equivalence",
        "c1_plan_1_only", "no_profile_pair", "no_legacy_qualification",
    }
    from_identity = record.get("from_case_input_identity")
    to_identity = record.get("to_case_input_identity")
    source_ref = record.get("source_transition_ref")
    geometry = dict(fixed_c2_geometry)
    if (type(admission_identity) is not dict or set(admission_identity) != admission_keys
            or type(preparation_source) is not dict
            or type(current_identity) is not dict or set(current_identity) != _CASE_INPUT_KEYS
            or set(record) != expected_record_keys
            or record.get("schema") != SOURCE_TRANSITION_SCHEMA_V2
            or record.get("status") != "CLOSED_PREDECESSOR_AND_SOURCE_MAPS_VERIFIED"
            or type(record.get("source_run_id")) is not str or not record["source_run_id"]
            or record.get("changed_paths") != sorted(
                _COLD_RETRY_ONLY_SOURCE_DELTA_V1 if source_delta is None else source_delta)
            or type(from_identity) is not dict or set(from_identity) != _CASE_INPUT_KEYS
            or type(to_identity) is not dict or set(to_identity) != _CASE_INPUT_KEYS
            or type(source_ref) is not dict
            or set(source_ref) != {"path", "sha256", "size_bytes"}
            or type(source_ref.get("path")) is not str or not source_ref["path"]
            or type(source_ref.get("sha256")) is not str
            or _DIGEST.fullmatch(source_ref["sha256"]) is None
            or type(source_ref.get("size_bytes")) is not int or source_ref["size_bytes"] <= 0):
        raise ValueError("cold retry admission/transition metadata has an unsupported exact shape")

    prep_root = record.get("from_repo_root")
    prep_head = record.get("from_head")
    from_closure = record.get("from_source_closure_sha256")
    to_closure = record.get("to_source_closure_sha256")
    prep_bindings = preparation_source.get("source_bindings")
    primary = prep_bindings.get("primary_repo") if type(prep_bindings) is dict else None
    to_root = record.get("to_repo_root")
    if (type(to_root) is not str or not to_root.startswith("/") or "\\" in to_root
            or to_root == prep_root
            or prep_root != current_preparation_source_root
            or prep_root != preparation_source.get("preparation_source_root")
            or prep_head != preparation_source.get("preparation_source_head")
            or from_closure != admission_identity.get("source_closure_sha256")
            or from_closure != preparation_source.get("preparation_source_closure_sha256")
            or from_closure != current_preparation_source_closure_sha256
            or type(primary) is not dict or primary.get("repo") != prep_root
            or primary.get("head") != prep_head
            or primary.get("status") != "clean"
            or to_closure != current_identity.get("source_closure_sha256")
            or from_closure == to_closure):
        raise ValueError("cold admission source identity is not the predecessor side of this retry transition")

    for key in admitted_fields:
        if from_identity[key] != admission_identity[key]:
            raise ValueError(f"cold retry transition does not bind the admitted predecessor {key}")
    for key in _CASE_INPUT_KEYS:
        if to_identity[key] != current_identity[key]:
            raise ValueError(f"cold retry transition does not bind the admitted/current {key}")
    stable_keys = _CASE_INPUT_KEYS - {"input_identity_sha256", "source_closure_sha256"}
    if any(from_identity[key] != to_identity[key] for key in stable_keys):
        raise ValueError("cold retry transition changed a retained scientific input identity")
    if (to_identity["case_id"] != current_identity["case_id"]
            or to_identity["subject_id"] != current_identity["subject_id"]
            or admission_identity.get("native_config_sha256") != current_identity["native_config_sha256"]
            or admission_identity.get("stage2_config_sha256") != current_identity["stage2_config_sha256"]
            or admission_identity.get("frozen_stage1_recipe_sha256")
                != current_identity["frozen_stage1_recipe_sha256"]
            or admission_identity.get("fixed_c2_geometry") != geometry
            or admission_identity.get("fixed_c2_geometry_sha256") != _canonical_sha256(geometry)):
        raise ValueError("cold retry transition changed the admitted config, recipe, case, or geometry")


def validate_five_failed_trial_admission_transition_v1(**kwargs) -> None:
    """Use the same sealed admission checks with the explicit five-stop source delta."""
    validate_cold_retry_only_admission_transition_v1(
        **kwargs, source_delta=_FIVE_FAILED_TRIAL_SOURCE_DELTA_V1)


def load_postroute_source_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind a read-only postroute resume to its exact four-file runtime bridge.

    This uses the same v2 transition record and identity checks as optimizer
    continuation, but its allowed delta is disjointly scoped to the actual
    postroute runner/dispatcher/handler/helper changes. The normal optimizer
    loader above retains its original six-changed-source requirement.
    """
    postroute_sources = set(_POSTROUTE_SOURCE_DELTA_V1)
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=source_identity, successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=postroute_sources,
        required_changed_paths=postroute_sources,
        required_current_sources=_REQUIRED_SUCCESSOR_SOURCES_V2 | {
            "tools/parameterized_displacement_v1/case_cloud_profile_postroute_v1.py",
        },
    )


def load_postroute_sampler_reference_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind a postroute resume with the isolated FP64 dense-reference update.

    The exact existing four-file postroute delta is extended by only the
    matched-input numerical qualification module. The ordinary optimizer
    continuation loader and the four-file postroute loader remain unchanged.
    """
    scoped_sources = set(_POSTROUTE_SAMPLER_REFERENCE_DELTA_V1)
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=source_identity, successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=scoped_sources,
        required_changed_paths=scoped_sources,
        required_current_sources=_REQUIRED_SUCCESSOR_SOURCES_V2 | {
            "tools/parameterized_displacement_v1/case_cloud_profile_postroute_v1.py",
            "tools/parameterized_displacement_v1/case_numerical_qualification_v2.py",
        },
    )


def load_postroute_preparation_sampler_reference_transition_v1(
    ref: Mapping[str, Any], *, trusted_root: str | Path, source_run_id: str,
    source_identity: Mapping[str, Any] | None, successor_identity: Mapping[str, Any] | None,
    current_source_pin_manifest: Mapping[str, str], current_case_input_identity: Mapping[str, Any],
    current_repo_root: str, current_head: str,
) -> VerifiedSourceTransitionV2:
    """Bind the original recipe/checkpoint map to the postroute reference build.

    The ordinary optimizer bridge remains exactly its six-source contract.
    This explicit postroute-preparation scope permits those six sources plus
    the postroute handler and the dense numerical-reference module, and no
    other changed path.
    """
    scoped_sources = set(_POSTROUTE_PREPARATION_SAMPLER_REFERENCE_DELTA_V1)
    return _load_source_transition_v2_scoped(
        ref, trusted_root=trusted_root, source_run_id=source_run_id,
        source_identity=source_identity, successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=current_case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
        allowed_changed_paths=scoped_sources,
        required_changed_paths=scoped_sources,
        required_current_sources=scoped_sources,
    )


def successor_optimizer_contract_v1(original: Mapping[str, Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the actual optimizer block, changing only its retry field."""
    _need(type(original) is dict and type(policy) is dict
          and original.get("max_retries_per_step") == policy.get("source_max_retries") == 5,
          "optimizer successor source contract differs")
    updated = dict(original)
    updated["max_retries_per_step"] = policy["successor_max_retries"]
    _need(set(updated) == set(original) and all(
        updated[key] == original[key] and type(updated[key]) is type(original[key])
        for key in original if key != "max_retries_per_step"),
        "optimizer successor changed another training setting")
    return updated


def _valid_pin_shape(ref: Any, label: str) -> dict[str, Any]:
    _need(type(ref) is dict and set(ref) == {"path", "sha256", "size_bytes"}
          and type(ref.get("path")) is str and Path(ref["path"]).is_absolute()
          and type(ref.get("size_bytes")) is int and ref["size_bytes"] > 0,
          f"{label} source pin is malformed")
    _valid_sha(ref.get("sha256"), f"{label} SHA")
    return dict(ref)


def _validate_original_checkpoint_metadata(envelope, *, expected_identity, expected_config_contract,
                                           expected_run_id):
    module = sys.modules.get(_CHECKPOINT_DIAGNOSTIC_MODULE)
    source = Path(__file__).with_name("displacement_checkpoint_diagnostic_v1.py").resolve(strict=True)
    if module is not None:
        module_source = getattr(module, "__file__", None)
        if type(module_source) is not str or Path(module_source).resolve(strict=True) != source:
            raise ImportError("checkpoint diagnostic validator is not the adjacent pinned source")
    else:
        spec = importlib.util.spec_from_file_location(_CHECKPOINT_DIAGNOSTIC_MODULE, source)
        if spec is None or spec.loader is None:
            raise ImportError("pinned checkpoint diagnostic validator is unavailable")
        module = importlib.util.module_from_spec(spec)
        sys.modules[_CHECKPOINT_DIAGNOSTIC_MODULE] = module
        spec.loader.exec_module(module)
    return module.validate_checkpoint_metadata_v1(
        envelope, expected_identity=expected_identity,
        expected_config_contract=expected_config_contract, expected_run_id=expected_run_id,
    )


def _state_contract(optimizer_contract: Mapping[str, Any]) -> dict[str, Any]:
    _need(type(optimizer_contract) is dict and "max_steps" in optimizer_contract,
          "checkpoint optimizer contract is malformed")
    return {key: value for key, value in optimizer_contract.items() if key != "max_steps"}


@dataclass(frozen=True, slots=True)
class VerifiedSourceTransitionV2:
    """Pinned predecessor→current source bridge issued by the metadata validator."""

    _record_json: str = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def _verified_record(self) -> dict[str, Any]:
        _need(self._seal is _SOURCE_TRANSITION_SEAL,
              "source transition is not a validated predecessor bridge")
        return json.loads(self._record_json)

    @property
    def public_record(self) -> dict[str, Any]:
        record = self._verified_record()
        return {key: value for key, value in record.items()
                if key not in {"from_source_pin_map", "to_source_pin_map"}}

    @property
    def from_source_pin_map(self) -> dict[str, str]:
        return dict(self._verified_record()["from_source_pin_map"])

    @property
    def to_source_pin_map(self) -> dict[str, str]:
        return dict(self._verified_record()["to_source_pin_map"])

    @property
    def from_repo_root(self) -> str:
        return self._verified_record()["from_repo_root"]

    @property
    def from_head(self) -> str:
        return self._verified_record()["from_head"]

    @property
    def to_repo_root(self) -> str:
        return self._verified_record()["to_repo_root"]

    @property
    def to_head(self) -> str:
        return self._verified_record()["to_head"]

    @property
    def from_case_input_identity(self) -> dict[str, Any]:
        return dict(self._verified_record()["from_case_input_identity"])

    @property
    def to_case_input_identity(self) -> dict[str, Any]:
        return dict(self._verified_record()["to_case_input_identity"])

    def source_transition_sha256(self) -> str:
        return self._verified_record()["source_transition_ref"]["sha256"]


def require_verified_source_transition_v2(value: Any) -> VerifiedSourceTransitionV2:
    _need(type(value) is VerifiedSourceTransitionV2,
          "source transition must be the exact v2 validated object")
    value._verified_record()
    return value


def _preclosed_source_map_matches_transition_v1(
    predecessor_plan: Mapping[str, Any], transition: VerifiedSourceTransitionV2,
) -> bool:
    """Join the retained plan to the exact verified predecessor source map."""
    if type(predecessor_plan) is not dict:
        return False
    checked = require_verified_source_transition_v2(transition)
    predecessor_map = predecessor_plan.get("source_pin_map")
    return type(predecessor_map) is dict and predecessor_map == checked.from_source_pin_map


def _source_config_pin_matches_transition_v1(
    predecessor_pin: Mapping[str, Any], current_pin: Mapping[str, Any],
    transition: VerifiedSourceTransitionV2,
) -> bool:
    """Permit a config pin's repo-root relocation only when both sealed maps agree."""
    checked = require_verified_source_transition_v2(transition)
    if type(predecessor_pin) is not dict or type(current_pin) is not dict:
        return False
    if predecessor_pin == current_pin:
        return True
    if set(predecessor_pin) != set(current_pin) or not {"path", "sha256"} <= set(predecessor_pin):
        return False
    old_path = predecessor_pin.get("path")
    new_path = current_pin.get("path")
    digest = predecessor_pin.get("sha256")
    if (type(old_path) is not str or type(new_path) is not str
            or type(digest) is not str or _DIGEST.fullmatch(digest) is None
            or current_pin.get("sha256") != digest):
        return False
    old_root = checked.from_repo_root
    new_root = checked.to_repo_root
    old_prefix, new_prefix = old_root + "/", new_root + "/"
    if not old_path.startswith(old_prefix) or not new_path.startswith(new_prefix):
        return False
    relative = old_path[len(old_prefix):]
    if (not relative or relative != new_path[len(new_prefix):]
            or "\\" in relative
            or any(part in {"", ".", ".."} for part in PurePosixPath(relative).parts)):
        return False
    if set(predecessor_pin) - {"path"} != set(current_pin) - {"path"}:
        return False
    if any(predecessor_pin[key] != current_pin[key]
           for key in set(predecessor_pin) - {"path"}):
        return False
    return (checked.from_source_pin_map.get(relative) == digest
            and checked.to_source_pin_map.get(relative) == digest)


@dataclass(frozen=True, slots=True)
class OptimizerOnlyFailedLineSearchSuccessorV2:
    _record_json: str = field(repr=False, compare=False)
    _state: Mapping[str, Any] = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    @property
    def public_record(self) -> dict[str, Any]:
        _need(self._seal is _SEAL, "optimizer-only successor seal is invalid")
        return json.loads(self._record_json)

    @property
    def optimizer_state(self) -> dict[str, Any]:
        _need(self._seal is _SEAL, "optimizer-only successor seal is invalid")
        state = dict(self._state)
        state["config_contract"] = dict(self._state["config_contract"])
        state["diagnostics"] = dict(self._state["diagnostics"])
        state["pairs"] = [dict(pair) for pair in self._state["pairs"]]
        return state


def build_optimizer_only_line_search_successor_v2(
    *, checkpoint_envelope: Mapping[str, Any], source_checkpoint_ref: Mapping[str, Any],
    source_identity: Mapping[str, Any], successor_identity: Mapping[str, Any],
    case_input_identity: Mapping[str, Any], source_run_id: str, successor_run_id: str,
    policy_ref: Mapping[str, Any], runner_ref: Mapping[str, Any],
    source_transition_ref: Mapping[str, Any], source_transition_trusted_root: str | Path,
    current_source_pin_manifest: Mapping[str, str], current_repo_root: str,
    current_head: str, cold_retry_only_source_delta: bool = False,
) -> OptimizerOnlyFailedLineSearchSuccessorV2:
    """Reopen a failed F4 line search with the same prepared physical inputs."""
    checkpoint_pin = _valid_pin_shape(source_checkpoint_ref, "failed checkpoint")
    policy_pin = _valid_pin_shape(policy_ref, "search policy")
    runner_pin = _valid_pin_shape(runner_ref, "candidate runner")
    _need(type(source_identity) is dict and type(successor_identity) is dict
          and set(successor_identity) == set(source_identity),
          "successor checkpoint identity fields differ")
    transition_loader = (load_cold_retry_only_source_transition_v1
                         if cold_retry_only_source_delta else load_source_transition_v2)
    transition = transition_loader(
        source_transition_ref, trusted_root=source_transition_trusted_root,
        source_run_id=source_run_id, source_identity=source_identity,
        successor_identity=successor_identity,
        current_source_pin_manifest=current_source_pin_manifest,
        current_case_input_identity=case_input_identity,
        current_repo_root=current_repo_root, current_head=current_head,
    )
    transition_record = transition.public_record
    old_optimizer = source_identity.get("optimizer_contract")
    new_optimizer = successor_identity.get("optimizer_contract")
    _need(type(old_optimizer) is dict and type(new_optimizer) is dict
          and set(new_optimizer) == set(old_optimizer)
          and old_optimizer.get("max_retries") == 5 and type(old_optimizer.get("max_retries")) is int
          and new_optimizer.get("max_retries") == 10 and type(new_optimizer.get("max_retries")) is int,
          "checkpoint successor must change only optimizer retries 5 to 10")
    _need(all(old_optimizer[key] == new_optimizer[key]
              and type(old_optimizer[key]) is type(new_optimizer[key])
              for key in old_optimizer if key != "max_retries"),
          "optimizer successor changes a setting beyond max_retries")
    _need(all(source_identity[key] == successor_identity[key]
              for key in source_identity if key not in {
                  "optimizer_contract", "source_closure_sha256", "case_input_identity_sha256"}),
          "optimizer-only successor changes physical/native/device/geometry identity")
    _need(type(case_input_identity) is dict and set(case_input_identity) == _CASE_INPUT_KEYS
          and case_input_identity.get("case_id") == source_identity.get("case_id"),
          "runtime-derived case-input identity is malformed")
    for key, identity_key in (
        ("input_identity_sha256", "case_input_identity_sha256"),
        ("source_closure_sha256", "source_closure_sha256"),
        ("native_config_sha256", "native_config_sha256"),
        ("stage2_config_sha256", "stage2_config_sha256"),
    ):
        _valid_sha(case_input_identity.get(key), f"case input {key}")
        _need(case_input_identity[key] == successor_identity[identity_key],
              "runtime-derived case-input identity differs from successor checkpoint")
    _need(transition_record.get("to_case_input_identity") == dict(case_input_identity)
          and transition_record.get("from_case_input_identity", {}).get("input_identity_sha256")
          == source_identity.get("case_input_identity_sha256"),
          "source transition does not bind the original and prepared case identities")
    for key in _CASE_INPUT_KEYS - {
        "case_id", "subject_id", "input_identity_sha256", "source_closure_sha256",
        "native_config_sha256", "stage2_config_sha256",
    }:
        _valid_sha(case_input_identity.get(key), f"case input {key}")
    validated = _validate_original_checkpoint_metadata(
        checkpoint_envelope, expected_identity=source_identity,
        expected_config_contract=_state_contract(old_optimizer), expected_run_id=source_run_id,
    )
    state = checkpoint_envelope["optimizer_state"]
    _need(state.get("attempted_steps") == state.get("accepted_steps") + 1,
          "failed-line-search checkpoint is not at one rejected unaccepted step")
    _need(type(source_run_id) is str and source_run_id
          and type(successor_run_id) is str and successor_run_id
          and source_run_id != successor_run_id,
          "a distinct successor run ID is required")
    updated_contract = _state_contract(new_optimizer)
    successor_state = dict(state)
    successor_state["config_contract"] = updated_contract
    successor_state["status"] = "continuation_required"
    record = {
        "schema": SUCCESSOR_SCHEMA_V2, "status": SUCCESSOR_STATUS_V1,
        "source_checkpoint_ref": checkpoint_pin, "policy_ref": policy_pin,
        "runner_ref": runner_pin, "source_run_id": source_run_id,
        "successor_run_id": successor_run_id,
        "source_checkpoint_identity": dict(source_identity),
        "successor_checkpoint_identity": dict(successor_identity),
        "case_input_identity": dict(case_input_identity),
        "source_transition": transition_record,
        "source_optimizer_state_status": "failed_line_search",
        "successor_optimizer_state_status": "continuation_required",
        "search_budget_change": {"field": "max_retries", "from": 5, "to": 10},
        "preserved_optimizer_state_fields": sorted(set(state) - {"status", "config_contract"}),
        "optimizer_updates_performed": 0, "objective_evaluations_performed": 0,
        "checkpoint_written": False, "diagnostic_metadata": validated,
    }
    record_json = json.dumps(record, sort_keys=True, indent=2, allow_nan=False)
    return OptimizerOnlyFailedLineSearchSuccessorV2(record_json, successor_state, _SEAL)


def classify_coarse_line_search_stall_v1(
    result: Mapping[str, Any], *, factor: int, policy: Mapping[str, Any],
    restored_state_safety: Any,
) -> dict[str, Any] | None:
    """Allow only safe rejected searches at factors 4/2 to continue at next level."""
    if (type(policy) is not dict or policy.get("schema") != POLICY_SCHEMA_V1
            or factor not in policy.get("coarse_stall_factors", [])
            or type(result) is not dict or result.get("status") != "failed_line_search"
            or type(result.get("optimizer_state")) is not dict
            or type(restored_state_safety) not in (tuple, list)
            or len(restored_state_safety) != 2 or restored_state_safety[0] is not True
            or type(restored_state_safety[1]) is not dict):
        return None
    state = result["optimizer_state"]
    last_step = state.get("attempted_steps")
    accepted_steps = state.get("accepted_steps")
    retries = policy.get("successor_max_retries")
    if (type(factor) is not int or type(last_step) is not int
            or type(accepted_steps) is not int or last_step != accepted_steps + 1
            or type(retries) is not int or retries != 10
            or policy.get("backtracking_decay") != 0.5):
        return None
    events = result.get("events")
    if type(events) is not list:
        return None
    rejected = [event for event in events if type(event) is dict and event.get("step") == last_step]
    if len(rejected) != retries + 1:
        return None
    for retry, event in enumerate(rejected):
        loss = event.get("loss")
        if (event.get("retry") != retry or event.get("safe") is not True
                or event.get("alpha") != 0.5 ** retry
                or event.get("objective_evaluated") is not True
                or event.get("armijo_pass") is not False or event.get("accepted") is not False
                or type(loss) not in (int, float) or not math.isfinite(float(loss))):
            return None
    return {
        "schema": "displacement_coarse_line_search_stall_transition_v1",
        "status": "stalled_line_search_continued", "converged": False,
        "factor": factor, "optimizer_status": "failed_line_search",
        "accepted_steps": state.get("accepted_steps"), "attempted_steps": last_step,
        "rejected_safe_proposals": len(rejected),
        "restored_state_safety": dict(restored_state_safety[1]),
        "next_factor_action": "continue_from_last_accepted_controls",
    }


_FIVE_FAILED_TRIAL_POLICY_KEYS_V1 = {
    "schema", "failed_trial_count", "optimizer_max_retries", "backtracking_decay",
    "coarse_stall_factors", "terminal_factor", "terminal_status",
    "reset_after_accepted_update", "require_all_trials_safe_and_finite",
}


def validate_five_failed_trial_authorization_v1(record: Mapping[str, Any]) -> dict[str, Any]:
    raise ValueError("Historical displacement recovery authorization is unavailable in the public release")


def load_five_failed_trial_level_stop_v1(
    policy_ref: Mapping[str, Any], *, policy_trusted_root: str | Path,
    authorization_ref: Mapping[str, Any], authorization_trusted_root: str | Path,
) -> dict[str, Any]:
    """Load explicit stop policy and human authority from exact bounded pins."""
    policy = validate_five_failed_trial_policy_v1(
        _read_pinned_json(policy_ref, policy_trusted_root, "five-failed-trial stop policy"))
    authorization = validate_five_failed_trial_authorization_v1(
        _read_pinned_json(authorization_ref, authorization_trusted_root,
                          "five-failed-trial investigator authorization"))
    return {
        "schema": "displacement_five_failed_trial_level_stop_binding_v1",
        "policy_ref": dict(policy_ref),
        "authorization_ref": dict(authorization_ref),
        "policy": policy,
        "authorization": authorization,
    }


def validate_five_failed_trial_level_stop_request_v1(
    plan: Mapping[str, Any], *, route_case_id: str, route_subject_id: str,
) -> dict[str, Any] | None:
    """Validate shared stop-policy binding and optional retained-state adoption.

    A fresh case needs only the policy and investigator-authority pins.  A
    predecessor level is an independent optional adoption record, so generic
    cases do not acquire P026 checkpoint/journal dependencies.
    """
    request = plan.get("failed_trial_level_stop") if type(plan) is dict else None
    if request is None:
        return None
    base_required = {
        "schema", "policy_ref", "policy_trusted_root", "authorization_ref",
        "authorization_trusted_root",
    }
    _need(type(request) is dict and frozenset(request) in {
              frozenset(base_required), frozenset(base_required | {"preclosed_level"})}
          and request.get("schema") == "case_displacement_five_failed_trial_level_stop_request_v1",
          "five-failed-trial policy/authority request fields differ")
    for name in ("policy_ref", "authorization_ref"):
        _valid_pin_shape(request[name], "five-failed-trial " + name)
    for name in ("policy_trusted_root", "authorization_trusted_root"):
        _canonical_linux_root(request.get(name), "five-failed-trial " + name)
    prior = request.get("preclosed_level")
    if prior is not None:
        prior_keys = {"factor", "plan_ref", "manifest_ref", "journal_ref",
                      "checkpoint_ref", "trusted_root", "source_run_id",
                      "source_transition_ref", "source_transition_trusted_root"}
        _need(type(prior) is dict and set(prior) == prior_keys
              and type(prior.get("factor")) is int and prior["factor"] == 4
              and type(prior.get("source_run_id")) is str and prior["source_run_id"]
              and prior["source_run_id"] != plan.get("run_id")
              and type(prior.get("trusted_root")) is str,
              "five-failed-trial retained coarse-level binding differs")
        _canonical_linux_root(prior["trusted_root"], "five-failed-trial predecessor root")
        _valid_pin_shape(prior["source_transition_ref"], "five-failed-trial source transition")
        _canonical_linux_root(prior["source_transition_trusted_root"],
                              "five-failed-trial source transition")
        for name in ("plan_ref", "manifest_ref", "journal_ref", "checkpoint_ref"):
            _valid_pin_shape(prior[name], "five-failed-trial predecessor " + name)
    elif "preclosed_level" in request:
        _need(prior is None, "fresh five-failed-trial route cannot carry a malformed predecessor")
    policy = validate_five_failed_trial_policy_v1(
        _read_pinned_json(request["policy_ref"], request["policy_trusted_root"],
                          "five-failed-trial stop policy"))
    _need(plan.get("phase") == "patient"
          and plan.get("qualification_scope") == "case_displacement_cloud_patient_v1"
          and plan.get("case_id") == route_case_id
          and plan.get("subject_id") == route_subject_id
          and (prior is None or prior["factor"] in policy["coarse_stall_factors"]),
          "five-failed-trial continuation is not bound to this admitted generic patient plan")
    return dict(request)


def load_preclosed_failed_trial_metadata_v1(
    request: Mapping[str, Any], *, current_plan: Mapping[str, Any],
    current_case_input_identity: Mapping[str, Any],
    source_transition: VerifiedSourceTransitionV2,
) -> dict[str, Any]:
    """Open a closed predecessor's pinned plan/manifest/journal without tensors."""
    checked_transition = require_verified_source_transition_v2(source_transition)
    prior = request.get("preclosed_level") if type(request) is dict else None
    _need(type(prior) is dict, "preclosed level adoption is absent")
    root = prior["trusted_root"]
    predecessor_plan = _read_pinned_json(prior["plan_ref"], root, "preclosed predecessor plan")
    manifest = _read_pinned_json(prior["manifest_ref"], root, "preclosed predecessor manifest")
    source_record = checked_transition.public_record
    factor = prior["factor"]
    _need(predecessor_plan.get("phase") == "patient"
          and predecessor_plan.get("run_id") == prior["source_run_id"]
          and predecessor_plan.get("case_id") == current_plan.get("case_id")
          and predecessor_plan.get("subject_id") == current_plan.get("subject_id")
          and manifest.get("run_id") == predecessor_plan.get("run_id")
          and manifest.get("case_id") == predecessor_plan.get("case_id")
          and manifest.get("subject_id") == predecessor_plan.get("subject_id")
          and manifest.get("status") == "failed"
          and manifest.get("source_closure_sha256") == predecessor_plan.get("source_closure_sha256")
          and manifest.get("case_input_identity_sha256")
             == source_record.get("from_case_input_identity", {}).get("input_identity_sha256")
          and predecessor_plan.get("source_closure_sha256")
             == source_record.get("from_source_closure_sha256")
          and source_record.get("to_case_input_identity") == dict(current_case_input_identity)
          and source_record.get("to_source_closure_sha256") == current_plan.get("source_closure_sha256")
          and _preclosed_source_map_matches_transition_v1(predecessor_plan, checked_transition),
          "preclosed predecessor and current authenticated source transition differ")
    for key in ("native_config", "stage2_config"):
        _need(_source_config_pin_matches_transition_v1(
                  predecessor_plan.get(key), current_plan.get(key), checked_transition),
              f"preclosed predecessor changed physical config bytes or source-map binding: {key}")
    for key in ("case_manifest", "stage1_manifest", "frozen_stage1_recipe"):
        _need(predecessor_plan.get(key) == current_plan.get(key),
              f"preclosed predecessor changed physical case input/config: {key}")
    levels = manifest.get("optimizer_levels")
    _need(type(levels) is list and levels and levels[-1].get("factor") == factor
          and levels[-1].get("status") == "failed_line_search"
          and levels[-1].get("continuation_checkpoint") == prior["checkpoint_ref"],
          "preclosed level is not the last failed level in the pinned manifest")
    level = levels[-1]
    accepted = level.get("accepted_steps")
    _need(type(accepted) is int and accepted >= 0,
          "preclosed failed level has no accepted-step counter")
    failed_step = accepted + 1
    journal_path = Path(prior["journal_ref"]["path"])
    _no_reparse(journal_path, "preclosed optimization journal")
    journal_path = journal_path.resolve(strict=True)
    trusted = Path(root).resolve(strict=True)
    try:
        journal_path.relative_to(trusted)
    except ValueError as exc:
        raise ValueError("preclosed optimization journal escaped its trusted root") from exc
    journal_pin = _pin_metadata_file_v1(journal_path, max_bytes=16 * 1024**2)
    _need(journal_pin == prior["journal_ref"] and journal_pin["size_bytes"] <= 16 * 1024**2,
          "preclosed optimization journal pin changed or exceeds metadata bound")
    rows = []
    with journal_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            _need(len(line) <= 65536, "preclosed journal row exceeds metadata bound")
            if not line.strip():
                continue
            row = json.loads(
                line,
                object_pairs_hook=_strict_json_object_pairs_hook_v1(
                    "preclosed optimization journal row",
                ),
            )
            if row.get("factor") == factor and row.get("step") == failed_step:
                rows.append(row)
    # The retained old run may contain more than five rejects because it used
    # its historical six-candidate search.  The first five are the proof for
    # this policy; all additional historical rows remain retained verbatim.
    rows.sort(key=lambda row: row.get("retry", -1))
    _need(len(rows) >= 5 and [row.get("retry") for row in rows[:5]] == list(range(5)),
          "preclosed journal lacks the first five ordered failed trials")
    trial_proof = {"factor": factor, "accepted_steps": accepted,
                   "failed_step": failed_step, "events": rows[:5]}
    return {
        "schema": "displacement_preclosed_failed_trial_metadata_v1",
        "predecessor_plan": predecessor_plan,
        "manifest": manifest,
        "level_record": level,
        "trial_proof": trial_proof,
        "historical_candidate_count": len(rows),
        "checkpoint_ref": dict(prior["checkpoint_ref"]),
        "journal_ref": dict(prior["journal_ref"]),
    }


def validate_five_failed_trial_policy_v1(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the five-admissible-evaluation stop policy without changing objective config."""
    _need(type(policy) is dict and set(policy) == _FIVE_FAILED_TRIAL_POLICY_KEYS_V1
          and policy.get("schema") == "displacement_five_failed_trial_level_stop_v1"
          and policy.get("failed_trial_count") == 5
          and type(policy.get("failed_trial_count")) is int
          and policy.get("optimizer_max_retries") == 4
          and type(policy.get("optimizer_max_retries")) is int
          and policy.get("backtracking_decay") == 0.5
          and type(policy.get("backtracking_decay")) in (int, float)
          and policy.get("coarse_stall_factors") == [4, 2]
          and policy.get("terminal_factor") == 1
          and type(policy.get("terminal_factor")) is int
          and policy.get("terminal_status") == "stopped_no_acceptable_descent_step"
          and policy.get("reset_after_accepted_update") is True
          and policy.get("require_all_trials_safe_and_finite") is True,
          "five-failed-trial stop policy differs from its exact versioned contract")
    return dict(policy)


def _finite_trial_metadata_v1(value: Any) -> bool:
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is dict:
        return all(type(key) is str and _finite_trial_metadata_v1(item) for key, item in value.items())
    if type(value) in (list, tuple):
        return all(_finite_trial_metadata_v1(item) for item in value)
    return False


def finite_fov_rejected_proposal_v1(event: Any) -> bool:
    """Only finite, unevaluated anatomy-FOV infeasibility may keep backtracking."""
    return (type(event) is dict and event.get("safe") is False
            and event.get("accepted") is False and event.get("objective_evaluated") is False
            and event.get("armijo_pass") in (None, False) and event.get("loss") is None
            and type(event.get("safety")) is dict
            and event["safety"].get("status") == "failed_anatomy_fov"
            and _finite_trial_metadata_v1(event["safety"]))


def classify_admissible_failed_trial_sequence_v1(
    events: Any, *, attempted_step: int, policy: Mapping[str, Any], complete: bool,
) -> dict[str, Any] | None:
    """Validate every raw halving while counting only finite admissible rejections."""
    try:
        checked = validate_five_failed_trial_policy_v1(policy)
    except (TypeError, ValueError):
        return None
    if type(events) is not list or type(attempted_step) is not int or attempted_step < 1:
        return None
    eligible = []
    unsafe_fov = 0
    for retry, event in enumerate(events):
        if (type(event) is not dict or type(event.get("step")) is not int or event["step"] != attempted_step
                or type(event.get("retry")) is not int or event["retry"] != retry
                or type(event.get("alpha")) not in (int, float)
                or event["alpha"] != checked["backtracking_decay"] ** retry
                or event["alpha"] <= 0 or event.get("accepted") is not False):
            return None
        if finite_fov_rejected_proposal_v1(event):
            unsafe_fov += 1
            continue
        safety = event.get("safety")
        loss = event.get("loss")
        if (event.get("safe") is not True or type(safety) is not dict
                or not (safety.get("status") == "safe" or (
                    safety.get("status") == "fold_reported_only"
                    and safety.get("folding_policy") == "report_only"))
                or not _finite_trial_metadata_v1(safety)
                or event.get("objective_evaluated") is not True
                or event.get("armijo_pass") is not False
                or type(loss) not in (int, float) or not math.isfinite(float(loss))):
            return None
        eligible.append(event)
        if len(eligible) == checked["failed_trial_count"] and retry != len(events) - 1:
            return None
    if (len(eligible) != checked["failed_trial_count"] if complete
            else len(eligible) >= checked["failed_trial_count"]):
        return None
    return {"eligible_failed_evaluations": len(eligible),
            "unsafe_fov_proposals": unsafe_fov, "raw_candidate_count": len(events)}


def classify_five_failed_trial_level_stop_v1(
    result: Mapping[str, Any], *, factor: int, policy: Mapping[str, Any],
    restored_state_safety: Any,
) -> dict[str, Any] | None:
    """Require five admissible finite Armijo rejections; retain finite FOV-only probes."""
    try:
        checked_policy = validate_five_failed_trial_policy_v1(policy)
    except (TypeError, ValueError):
        return None
    if (factor not in (4, 2, 1) or type(factor) is not int
            or type(result) is not dict
            or result.get("status") != checked_policy["terminal_status"]
            or type(result.get("optimizer_state")) is not dict
            or type(restored_state_safety) not in (tuple, list)
            or len(restored_state_safety) != 2 or restored_state_safety[0] is not True
            or type(restored_state_safety[1]) is not dict):
        return None
    state = result["optimizer_state"]
    accepted = state.get("accepted_steps")
    attempted = state.get("attempted_steps")
    if (type(accepted) is not int or type(attempted) is not int
            or attempted != accepted + 1 or result.get("accepted_steps") != accepted):
        return None
    events = result.get("events")
    if type(events) is not list:
        return None
    rejected = [event for event in events if type(event) is dict and event.get("step") == attempted]
    sequence = classify_admissible_failed_trial_sequence_v1(
        rejected, attempted_step=attempted, policy=checked_policy, complete=True)
    if sequence is None:
        return None
    terminal = factor == checked_policy["terminal_factor"]
    transition = {
        "schema": "displacement_five_failed_trial_level_stop_transition_v1",
        "status": checked_policy["terminal_status"] if terminal else "stalled_line_search_continued",
        "converged": False,
        "factor": factor,
        "optimizer_status": checked_policy["terminal_status"],
        "accepted_steps": accepted,
        "attempted_steps": attempted,
        "failed_trial_count": checked_policy["failed_trial_count"],
        "rejected_safe_proposals": sequence["eligible_failed_evaluations"],
        "restored_state_safety": dict(restored_state_safety[1]),
        "next_factor_action": "stop_with_last_accepted_state" if terminal else "continue_from_last_accepted_controls",
    }
    if sequence["unsafe_fov_proposals"]:
        transition.update({"proof_sequence_schema": "displacement_admissible_failed_trial_sequence_v1",
                           "raw_candidate_count": sequence["raw_candidate_count"],
                           "unsafe_fov_proposals": sequence["unsafe_fov_proposals"]})
    return transition


def validate_preclosed_failed_trial_level_v1(
    level_record: Mapping[str, Any], state: Mapping[str, Any],
    trial_proof: Mapping[str, Any], *, policy: Mapping[str, Any],
    restored_state_safety: Any,
) -> dict[str, Any]:
    """Bind retained failed coarse-level metadata to the checkpoint and five-trial proof."""
    checked_policy = validate_five_failed_trial_policy_v1(policy)
    accepted = level_record.get("accepted_steps") if type(level_record) is dict else None
    attempted = state.get("attempted_steps") if type(state) is dict else None
    factor = level_record.get("factor") if type(level_record) is dict else None
    if (factor not in checked_policy["coarse_stall_factors"]
            or level_record.get("status") != "failed_line_search"
            or state.get("status") != "failed_line_search"
            or type(accepted) is not int or state.get("accepted_steps") != accepted
            or type(attempted) is not int or attempted != accepted + 1
            or state.get("function_evaluations") != level_record.get("function_evaluations")
            or state.get("safety_evaluations") != level_record.get("safety_evaluations")
            or type(state.get("loss")) not in (int, float)
            or not math.isfinite(float(state["loss"]))
            or state.get("loss") != level_record.get("end_loss")
            or type(trial_proof) is not dict
            or set(trial_proof) != {"factor", "accepted_steps", "failed_step", "events"}
            or trial_proof.get("factor") != factor
            or trial_proof.get("accepted_steps") != accepted
            or trial_proof.get("failed_step") != attempted):
        raise ValueError("preclosed failed level, checkpoint, and five-trial proof do not match")
    checked = classify_five_failed_trial_level_stop_v1({
        "status": checked_policy["terminal_status"],
        "accepted_steps": accepted,
        "optimizer_state": state,
        "events": trial_proof["events"],
    }, factor=factor, policy=checked_policy,
       restored_state_safety=restored_state_safety)
    if checked is None:
        raise ValueError("preclosed failed level lacks five consecutive safe finite rejected trials")
    return {
        "schema": "displacement_five_failed_trial_level_stop_transition_v1",
        "status": "stalled_line_search_continued",
        "converged": False,
        "factor": factor,
        "optimizer_status": "failed_line_search",
        "accepted_steps": accepted,
        "attempted_steps": attempted,
        "failed_trial_count": checked_policy["failed_trial_count"],
        "rejected_safe_proposals": checked_policy["failed_trial_count"],
        "optimizer_invocations_in_successor": 0,
        "next_factor_action": "continue_from_last_accepted_controls",
    }


__all__ = [
    "OptimizerOnlyFailedLineSearchSuccessorV2", "load_search_successor_policy_v1",
    "verify_source_checkpoint_pin_v1", "load_source_transition_v1",
    "load_source_transition_v2", "load_postroute_source_transition_v1",
    "load_cold_retry_only_source_transition_v1",
    "validate_cold_retry_only_preparation_binding_v1",
    "validate_cold_retry_only_admission_transition_v1",
    "load_postroute_sampler_reference_transition_v1",
    "load_postroute_preparation_sampler_reference_transition_v1",
    "successor_optimizer_contract_v1", "build_optimizer_only_line_search_successor_v2",
    "classify_coarse_line_search_stall_v1", "validate_cold_retry_only_plan_v1",
    "optimizer_retry_limit_for_level_v1", "coarse_stall_policy_for_route_v1",
    "validate_cold_retry_only_optimizer_config_v1",
    "validate_five_failed_trial_optimizer_config_v1",
    "validate_five_failed_trial_policy_v1", "classify_five_failed_trial_level_stop_v1",
    "finite_fov_rejected_proposal_v1", "classify_admissible_failed_trial_sequence_v1",
    "validate_preclosed_failed_trial_level_v1", "validate_five_failed_trial_authorization_v1",
    "load_preclosed_failed_trial_metadata_v1",
    "load_five_failed_trial_level_stop_v1", "validate_five_failed_trial_level_stop_request_v1",
    "load_five_failed_trial_source_transition_v1",
]
