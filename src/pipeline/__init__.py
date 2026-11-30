"""Pipeline entry points, loaded only when a public export is requested.

Metadata-only submodules must not initialize the numerical Stage-2 runtime.
The public objects remain those defined by dry_run and stage2_real.
"""
from importlib import import_module


__all__ = [
    "DryRunReport", "run_dry_run", "Stage2RealError", "Stage2ModeConfiguration",
    "Stage2PreflightReport", "build_mode_configuration", "preflight_stage2", "run_real_stage2",
]
_EXPORT_MODULES = {
    "DryRunReport": ".dry_run",
    "run_dry_run": ".dry_run",
    "Stage2RealError": ".stage2_real",
    "Stage2ModeConfiguration": ".stage2_real",
    "Stage2PreflightReport": ".stage2_real",
    "build_mode_configuration": ".stage2_real",
    "preflight_stage2": ".stage2_real",
    "run_real_stage2": ".stage2_real",
}


def __getattr__(name):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
