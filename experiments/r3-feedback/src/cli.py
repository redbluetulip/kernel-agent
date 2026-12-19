import argparse
import json
from pathlib import Path

from .config import ROOT, load_config, matrix


def parser_for(action):
    parser = argparse.ArgumentParser(description=f"R3 {action}: explicit mock/real modes; no automatic API/GPU probe")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "configs")
    if action == "check_environment":
        parser.add_argument("--no-gpu", action="store_true", help="Never import torch or initialize CUDA")
        parser.add_argument("--print-matrix", action="store_true")
        parser.add_argument("--output", type=Path)
    elif action == "analyze_results":
        parser.add_argument("--output", type=Path, required=True, help="Existing pilot directory")
    else:
        parser.add_argument("--prepared", type=Path, required=True)
        parser.add_argument("--mode", choices=("mock", "real"), required=action != "prepare_checkpoints")
        if action == "prepare_checkpoints":
            parser.add_argument("--measure", action="store_true", help="Measure frozen parents; requires explicit --mode")
        else:
            parser.add_argument("--output", type=Path, required=True)
        if action == "run_pilot":
            parser.add_argument("--selection", type=Path, required=True, help="selection_report.json")
            parser.add_argument("--max-units", type=int, help="Per-invocation processing limit; full plan stays 48")
            parser.add_argument("--max-api-calls", type=int, help="Cumulative cap, including rejected/rate-limited attempts")
            parser.add_argument("--resume", action="store_true", help="Assert output already exists; successful units always skipped")
            parser.add_argument("--retry-uncertain", action="store_true", help="Explicitly accept possible duplicate remote sampling/charge")
            parser.add_argument("--retry-rejected", action="store_true", help="Retry definitively rejected requests with unchanged protocol")
            parser.add_argument("--generate-only", action="store_true", help="Persist responses; use evaluate_candidates later")
    return parser


def main(action):
    parser = parser_for(action)
    args = parser.parse_args()
    try:
        if action == "analyze_results":
            from .analysis import analyze
            result = analyze(args.output)
            print(json.dumps({"analysis": str(args.output / "analysis"), "synthetic": result["synthetic"], "planned_units": result["planned_units"]}))
            return
        cfg = load_config(args.config_dir)
        if action == "check_environment":
            from .environment import check_environment
            from .experiment_logger import write_json
            result = check_environment(cfg, args.no_gpu)
            if args.print_matrix:
                result["matrix"] = matrix(cfg)
            if args.output:
                write_json(args.output, result)
        elif action == "prepare_checkpoints":
            from .checkpoint_manager import prepare
            from .selection_fidelity import measure_parents
            if args.measure and not args.mode:
                parser.error("--measure requires explicit --mode mock|real")
            manifest = prepare(cfg, args.prepared)
            result = {"manifest": manifest["manifest_hash"], "preparation": str(args.prepared), "gpu_or_api_used": False}
            if args.measure:
                measurements = measure_parents(cfg, args.prepared, args.mode == "mock")
                result = {"parents_passed": measurements["passed"], "synthetic": measurements["synthetic"]}
        elif action == "check_selection_fidelity":
            from .selection_fidelity import run_selection
            report = run_selection(cfg, args.prepared, args.output, args.mode == "mock")
            result = {"passed": report["passed"], "synthetic": report["synthetic"], "interpretation": report["interpretation"],
                      "tasks": {k: v["metrics"] for k, v in report["tasks"].items()}}
        elif action == "run_pilot":
            from .generation_runner import run_pilot
            if args.resume and not (args.output / "binding.json").exists():
                parser.error("--resume requires an existing pilot binding")
            result = run_pilot(cfg, args.prepared, args.selection, args.output, args.mode == "mock", args.max_units,
                               args.max_api_calls, args.retry_uncertain, args.retry_rejected, args.generate_only)
        elif action == "evaluate_candidates":
            from .generation_runner import evaluate_saved
            evaluate_saved(cfg, args.prepared, args.output, args.mode == "mock")
            result = {"evaluation_directory": str(args.output), "synthetic": args.mode == "mock"}
        else:
            parser.error("Unknown action")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.error(str(exc))
