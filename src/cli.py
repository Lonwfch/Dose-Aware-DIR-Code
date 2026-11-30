from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
from src.config.case_spec import CaseSpecError
from src.intake.case_selection import CaseSelectionError
from src.intake.case_source import CaseSourceError
from src.pipeline.dry_run import run_dry_run
from src.pipeline.stage2_real import (
    EXPERIMENTAL_KEEP_DOSE_NOCT_MODE,
    Stage2RealError,
    preflight_fixed_cohort_stage2,
    preflight_stage2,
    run_fixed_cohort_stage2,
    run_real_stage2,
)
from src.pipeline.learned_svf_real import (
    LearnedSVFRealError,
    run_learned_svf_memory_probe,
    run_real_learned_svf_inference,
    run_real_learned_svf_training,
)
from src.config.paths import resolve_project_paths
from src.intake.case_init import CaseInitError, init_case, validate_case
from src.intake.dicom_inventory import InventoryError, inventory_as_dict, inventory_patient
from src.evaluation.backfill import GATEE_ORGANS, backfill_completed_run, backfill_gatee_comparison
from src.export.medical_images import backfill_slicer_displacement_transforms, export_completed_run
from src.runtime.locking import WriterLease
from src.runtime.errors import RuntimeGuardError

def _parser():
    parser=argparse.ArgumentParser(description='code4 pipeline entry point')
    parser.add_argument('--dry-run',action='store_true',required=True)
    parser.add_argument('--data-root',type=Path); parser.add_argument('--results-root',type=Path); parser.add_argument('--cache-root',type=Path); parser.add_argument('--source-type')
    selectors=parser.add_mutually_exclusive_group(required=True); selectors.add_argument('--case-id'); selectors.add_argument('--case-manifest',type=Path); selectors.add_argument('--case-list',type=Path)
    return parser

def _stage2_parser():
    parser=argparse.ArgumentParser(description='code4 Stage-2 production runner')
    parser.add_argument('--data-root',type=Path); parser.add_argument('--results-root',type=Path); parser.add_argument('--cache-root',type=Path)
    selectors=parser.add_mutually_exclusive_group(required=True); selectors.add_argument('--case-id'); selectors.add_argument('--case-manifest',type=Path)
    parser.add_argument('--stage1-manifest',type=Path); parser.add_argument('--fixed-rtstruct',type=Path,help='current fixed RTSTRUCT to verify against Stage-1 provenance before loading'); parser.add_argument('--writer-runtime-root',type=Path,help='local runtime root whose lease covers every Stage-2 write (required for runs)'); parser.add_argument('--mode',choices=('Z0','R0','A1','A2','A3',EXPERIMENTAL_KEEP_DOSE_NOCT_MODE),required=True); parser.add_argument('--stage2-config',type=Path,help='optional explicit Stage-2 experiment YAML override'); parser.add_argument('--device',choices=('cuda','cpu'),default='cuda'); parser.add_argument('--optimization-policy',choices=('full','reduced'),default=None); parser.add_argument('--optimization-reason'); parser.add_argument('--fixed-cohort',action='store_true',help='use the fail-closed fixed-cohort reduced 4x/2x workflow'); parser.add_argument('--scheduler-mode',choices=('fixed','adaptive'),default='fixed',help='Stage-2 scheduler mode; adaptive is experimental opt-in'); parser.add_argument('--scheduler-config',type=Path,help='version-controlled adaptive scheduler YAML'); parser.add_argument('--jacobian-safety-config',type=Path,help='version-controlled Jacobian safety YAML'); parser.add_argument('--anatomy-fov-config',type=Path,help='version-controlled anatomy-FOV YAML'); parser.add_argument('--restart-from',type=Path,help='completed Stage-2 level checkpoint to resume after'); parser.add_argument('--organ',action='append',default=[]); parser.add_argument('--run-id'); parser.add_argument('--preflight',action='store_true')
    return parser


def _learned_svf_parser():
    parser = argparse.ArgumentParser(description="Learned-SVF production runner")
    sub = parser.add_subparsers(dest="learned_command", required=True)
    for command in ("memory-probe", "train", "infer"):
        current = sub.add_parser(command)
        current.add_argument("--data-root", type=Path)
        current.add_argument("--results-root", type=Path)
        current.add_argument("--cache-root", type=Path)
        selectors = current.add_mutually_exclusive_group(required=True)
        selectors.add_argument("--case-id")
        selectors.add_argument("--case-manifest", type=Path)
        current.add_argument("--stage1-manifest", type=Path)
        current.add_argument("--mode", choices=("A2",), required=True)
        current.add_argument("--stage2-config", type=Path, required=True)
        current.add_argument("--learned-config", type=Path, required=True)
        current.add_argument("--cohort-config", type=Path)
        current.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        current.add_argument("--run-id", required=True)
        if command == "infer":
            current.add_argument("--checkpoint", type=Path, required=True)
    return parser


def _learned_svf_main(argv):
    parser = _learned_svf_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    kwargs = dict(
        data_root=args.data_root, results_root=args.results_root,
        cache_root=args.cache_root, case_id=args.case_id,
        case_manifest=args.case_manifest, stage1_manifest=args.stage1_manifest,
        mode=args.mode, stage2_config=args.stage2_config,
        learned_config=args.learned_config, cohort_config=args.cohort_config,
        device=args.device, run_id=args.run_id,
    )
    try:
        if args.learned_command == "memory-probe":
            value = run_learned_svf_memory_probe(**kwargs)
        elif args.learned_command == "train":
            value = run_real_learned_svf_training(**kwargs)
        else:
            value = run_real_learned_svf_inference(
                **kwargs, checkpoint=args.checkpoint
            )
    except (
        LearnedSVFRealError, CaseSpecError, CaseSelectionError, CaseSourceError,
        FileNotFoundError, NotADirectoryError, ValueError, RuntimeError,
        MemoryError, torch.OutOfMemoryError, OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if getattr(value, "status", "completed") != "completed":
        print(
            f"error: Learned-SVF run ended with status={value.status}: "
            f"{getattr(value, 'failure_reason', None)}",
            file=sys.stderr,
        )
        return 1
    print(
        value.to_json()
        if hasattr(value, "to_json")
        else json.dumps({"status": getattr(value, "status", "completed")})
    )
    return 0


def _parameterized_svf_parser():
    parser = argparse.ArgumentParser(
        description="Opt-in physical control-lattice SVF production runner"
    )
    sub = parser.add_subparsers(dest="parameterized_command", required=True)
    for command in ("preflight", "run"):
        current = sub.add_parser(command)
        current.add_argument("--data-root", type=Path)
        current.add_argument("--results-root", type=Path)
        current.add_argument("--cache-root", type=Path)
        current.add_argument("--case-id", required=True)
        current.add_argument("--case-manifest", type=Path, required=True)
        current.add_argument(
            "--case-manifest-sha256", required=True,
            help="expected SHA-256 of the explicit case manifest YAML",
        )
        current.add_argument("--stage1-manifest", type=Path, required=True)
        current.add_argument(
            "--stage1-manifest-sha256", required=True,
            help="expected SHA-256 of the frozen Stage-1 artifact manifest",
        )
        current.add_argument("--fixed-rtstruct", type=Path, required=True)
        current.add_argument("--writer-runtime-root", type=Path, required=True)
        current.add_argument("--parameterized-config", type=Path, required=True)
        current.add_argument(
            "--parameterized-config-sha256", required=True,
            help="expected SHA-256 of the version-controlled Parameterized-SVF YAML",
        )
        current.add_argument("--run-id", required=True)
        current.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if command == "run":
            current.add_argument(
                "--restart-from", type=Path,
                help="completed parameterized_svf level checkpoint to resume after",
            )
    return parser


def preflight_parameterized_svf(**kwargs):
    from src.pipeline.parameterized_svf_real import preflight_parameterized_svf as run

    return run(**kwargs)


def run_parameterized_svf(**kwargs):
    from src.pipeline.parameterized_svf_real import run_parameterized_svf as run

    return run(**kwargs)


def _parameterized_svf_main(argv):
    parser = _parameterized_svf_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    kwargs = dict(
        data_root=args.data_root,
        results_root=args.results_root,
        cache_root=args.cache_root,
        case_id=args.case_id,
        case_manifest=args.case_manifest,
        case_manifest_sha256=args.case_manifest_sha256,
        stage1_manifest=args.stage1_manifest,
        stage1_manifest_sha256=args.stage1_manifest_sha256,
        fixed_rtstruct=args.fixed_rtstruct,
        writer_runtime_root=args.writer_runtime_root,
        parameterized_config=args.parameterized_config,
        parameterized_config_sha256=args.parameterized_config_sha256,
        run_id=args.run_id,
        device=args.device,
    )
    try:
        if args.parameterized_command == "preflight":
            value = preflight_parameterized_svf(**kwargs)
        else:
            with WriterLease(
                args.writer_runtime_root,
                job_id=f"parameterized-svf-{args.run_id}",
            ) as writer_lease:
                value = run_parameterized_svf(
                    **kwargs, writer_lease=writer_lease,
                    restart_from=args.restart_from,
                )
    except (
        FileNotFoundError, NotADirectoryError, ValueError, RuntimeError,
        MemoryError, torch.OutOfMemoryError, OSError, KeyError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    expected_status = "ready" if args.parameterized_command == "preflight" else "completed"
    actual_status = getattr(value, "status", None)
    if actual_status != expected_status:
        print(
            f"error: Parameterized-SVF {args.parameterized_command} ended with "
            f"status={actual_status}: {getattr(value, 'failure_reason', None)}",
            file=sys.stderr,
        )
        return 1
    print(
        value.to_json()
        if hasattr(value, "to_json")
        else json.dumps({"status": actual_status})
    )
    return 0


def _evaluate_parser():
    parser=argparse.ArgumentParser(description='Task-6 read-only evaluation backfill')
    parser.add_argument('--run-dir',type=Path,help='single completed Stage-2 run directory')
    parser.add_argument('--results-root',type=Path,default=Path('results'))
    parser.add_argument('--case-id')
    parser.add_argument('--gatee-comparison',action='store_true',help='backfill formal A1/A2(/A3) Gate-E runs and write rollup')
    parser.add_argument('--include-a3',action='store_true',help='include A3 in Gate-E comparison when completed')
    parser.add_argument('--backend', choices=('direct_svf', 'learned_svf'), default='direct_svf', help='comparison backend (Direct-SVF by default)')
    parser.add_argument('--organ',action='append',default=[],help='optional organ name override; repeatable')
    parser.add_argument('--evaluation-config',type=Path,help='explicit evaluation YAML for one completed run')
    return parser

def _parse_organs(values):
    result={}
    for value in values:
        if '=' in value:
            name,weight=value.split('=',1); result[name]=float(weight)
        else: result[value]=1.0
    return result

def _stage2_main(argv):
    parser=_stage2_parser()
    try: args=parser.parse_args(argv)
    except SystemExit as exc: return int(exc.code)
    try:
        organs = _parse_organs(args.organ) or None
    except (TypeError, ValueError) as exc:
        print(f'error: invalid --organ weight: {exc}', file=sys.stderr); return 1
    if args.preflight and args.restart_from is not None:
        print('error: --restart-from is only valid for an execution run, not --preflight', file=sys.stderr); return 1
    if args.fixed_cohort and args.optimization_policy == "full":
        print(
            'error: --fixed-cohort only permits the reduced resolution policy',
            file=sys.stderr,
        )
        return 1
    kwargs=dict(data_root=args.data_root,results_root=args.results_root,cache_root=args.cache_root,case_id=args.case_id,case_manifest=args.case_manifest,stage1_manifest=args.stage1_manifest,mode=args.mode,stage2_config=args.stage2_config,organ_weights=organs,device=args.device,resolution_reason=args.optimization_reason,scheduler_mode=args.scheduler_mode,scheduler_config_path=args.scheduler_config,jacobian_safety_config_path=args.jacobian_safety_config,anatomy_fov_config_path=args.anatomy_fov_config,fixed_rtstruct=args.fixed_rtstruct)
    if not args.fixed_cohort:
        kwargs["resolution_policy"] = args.optimization_policy or "full"
    try:
        if args.preflight:
            value = (
                preflight_fixed_cohort_stage2(**kwargs)
                if args.fixed_cohort
                else preflight_stage2(**kwargs)
            )
        elif args.writer_runtime_root is None:
            # The real runner will fail closed because every execution run must
            # name its local runtime lease root. This branch also keeps mocked CLI
            # dispatches side-effect free when no export is requested.
            run_function = run_fixed_cohort_stage2 if args.fixed_cohort else run_real_stage2
            value = run_function(
                **kwargs,
                run_id=args.run_id,
                restart_from=args.restart_from,
                writer_runtime_root=args.writer_runtime_root,
                writer_lease=None,
            )
        else:
            with WriterLease(
                args.writer_runtime_root,
                job_id=f"stage2-{args.run_id or 'run'}",
            ) as writer_lease:
                run_function = run_fixed_cohort_stage2 if args.fixed_cohort else run_real_stage2
                value = run_function(
                    **kwargs,
                    run_id=args.run_id,
                    restart_from=args.restart_from,
                    writer_runtime_root=args.writer_runtime_root,
                    writer_lease=writer_lease,
                )
                if getattr(value, "status", "completed") == "completed":
                    output_directory = (getattr(value, "provenance", {}) or {}).get("output_directory")
                    if output_directory:
                        export_completed_run(output_directory, data_root=args.data_root)

    except (Stage2RealError,CaseSpecError,CaseSelectionError,CaseSourceError,RuntimeGuardError,FileNotFoundError,NotADirectoryError,ValueError,MemoryError,torch.OutOfMemoryError,OSError,KeyError,RuntimeError) as exc:
        print(f'error: {exc}',file=sys.stderr); return 1
    if not args.preflight and getattr(value, "status", "completed") != "completed":
        print(
            f"error: Stage-2 run ended with status={value.status}: "
            f"{getattr(value, 'failure_reason', None)}",
            file=sys.stderr,
        )
        return 1
    print(value.to_json() if hasattr(value,'to_json') else json.dumps({'status':getattr(value,'status','completed')}))
    return 0

def _evaluate_main(argv):
    parser=_evaluate_parser()
    try:
        args=parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    if args.evaluation_config is not None and (args.organ or args.gatee_comparison):
        print('error: --evaluation-config cannot be combined with --organ or --gatee-comparison', file=sys.stderr)
        return 1
    organs = None if args.evaluation_config is not None else (
        tuple(args.organ) if args.organ else GATEE_ORGANS
    )
    case_id = args.case_id
    if case_id is None and args.evaluation_config is None:
        from src.config.learned_svf import default_learned_svf_cohort_path, load_learned_svf_cohort

        case_id = load_learned_svf_cohort(
            default_learned_svf_cohort_path()
        ).case_id
    try:
        if args.gatee_comparison:
            runs = [
                ("A1", "gatee_reduced_20260816_a1"),
                ("A2", "gatee_reduced_20260816_a2_final_01"),
            ]
            if args.include_a3:
                runs.append(("A3", "gatee_reduced_20260816_a3_final_01"))
            payload = backfill_gatee_comparison(
                results_root=args.results_root,
                case_id=case_id,
                runs=runs,
                organs=organs,
                backend=args.backend,
            )
        elif args.run_dir is not None:
            kwargs = {} if args.evaluation_config is None else {
                "evaluation_config_path": args.evaluation_config
            }
            payload = backfill_completed_run(args.run_dir, organs=organs, **kwargs)
        else:
            print('error: provide --run-dir or --gatee-comparison', file=sys.stderr)
            return 1
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _evaluate_dual_dvh_main(argv):
    parser = argparse.ArgumentParser(
        description="Opt-in support-conditioned SpinalCanal dual-DVH evaluation"
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="completed Stage-2 run directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="new separate output directory")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    from src.evaluation.dual_dvh import evaluate_run_directory
    try:
        payload = evaluate_run_directory(args.run_dir, args.output_dir)
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _export_parser():
    parser = argparse.ArgumentParser(description="Permanent Slicer-compatible medical-image export")
    parser.add_argument("--run-dir", type=Path, required=True, help="completed Stage-2 run directory")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser


def _export_main(argv):
    parser = _export_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        payload = export_completed_run(args.run_dir, data_root=args.data_root, output_dir=args.output_dir)
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _slicer_transform_backfill_parser():
    parser = argparse.ArgumentParser(
        description="Create Slicer displacement transforms from persisted canonical NIfTI vectors"
    )
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _slicer_transform_backfill_main(argv):
    parser = _slicer_transform_backfill_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        payload = backfill_slicer_displacement_transforms(
            args.export_dir, output_dir=args.output_dir
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0

def _case_parser():
    parser = argparse.ArgumentParser(description="Case inventory, init, and validation")
    sub = parser.add_subparsers(dest="case_command", required=True)
    inventory = sub.add_parser("inventory", help="discover courses and DICOM objects")
    inventory.add_argument("--patient-root", type=Path, required=True)
    inventory.add_argument("--data-root", type=Path)
    init = sub.add_parser("init", help="write one moving/fixed case.yaml")
    init.add_argument("--patient-root", type=Path, required=True)
    init.add_argument("--case-id", required=True)
    init.add_argument("--subject-id")
    init.add_argument("--moving-course")
    init.add_argument("--fixed-course")
    init.add_argument("--data-root", type=Path)
    init.add_argument("--force", action="store_true")
    validate = sub.add_parser("validate", help="validate case.yaml without Stage 1")
    validate.add_argument("--case-id", required=True)
    validate.add_argument("--data-root", type=Path)
    return parser


def _case_main(argv):
    parser = _case_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    paths = resolve_project_paths(data_root=args.data_root)
    try:
        if args.case_command == "inventory":
            inventory = inventory_patient(args.patient_root, data_root=paths.data_root)
            payload = inventory_as_dict(inventory)
        elif args.case_command == "init":
            payload = init_case(
                patient_root=args.patient_root,
                data_root=paths.data_root,
                case_id=args.case_id,
                subject_id=args.subject_id,
                moving_course=args.moving_course,
                fixed_course=args.fixed_course,
                force=args.force,
            )
        else:
            payload = validate_case(data_root=paths.data_root, case_id=args.case_id)
    except (CaseInitError, InventoryError, CaseSpecError, CaseSelectionError, CaseSourceError, FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, default=str))
    return 0


def main(argv=None):
    if argv is None: argv=sys.argv[1:]
    if argv and argv[0]=='learned-svf': return _learned_svf_main(argv[1:])
    if argv and argv[0]=='parameterized-svf': return _parameterized_svf_main(argv[1:])
    if argv and argv[0]=='stage2': return _stage2_main(argv[1:])
    if argv and argv[0]=='evaluate': return _evaluate_main(argv[1:])
    if argv and argv[0]=='evaluate-dual-dvh': return _evaluate_dual_dvh_main(argv[1:])
    if argv and argv[0]=='export-medical-images': return _export_main(argv[1:])
    if argv and argv[0]=='backfill-slicer-transforms': return _slicer_transform_backfill_main(argv[1:])
    if argv and argv[0]=='case': return _case_main(argv[1:])
    parser=_parser()
    try:
        try: args=parser.parse_args(argv)
        except SystemExit as exc: return int(exc.code)
        report=run_dry_run(data_root=args.data_root,results_root=args.results_root,cache_root=args.cache_root,case_id=args.case_id,case_manifest=args.case_manifest,case_list=args.case_list,source_type=args.source_type)
    except (CaseSpecError,CaseSelectionError,CaseSourceError,FileNotFoundError,NotADirectoryError,ValueError,OSError) as exc:
        print(f'error: {exc}',file=sys.stderr); return 1
    print(report.to_json()); return 0

if __name__=='__main__': raise SystemExit(main())
