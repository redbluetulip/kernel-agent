"""CLI defaults to a read-only plan; --execute explicitly enters the live loop."""
import argparse
import json
import os
from pathlib import Path
import sys

from .config import load_config, plan
from .controller import Controller
from .storage import read_json


def make_controller(config, run_dir):
    if config["agent"]["backend"] == "synthetic":
        from .synthetic import SyntheticBackend, SyntheticEvaluator
        return Controller(config, run_dir, SyntheticBackend(), SyntheticEvaluator(config["task"]["shape_ids"]))
    if os.name != "posix":
        raise RuntimeError("Live GPU runs must use Ubuntu-D/Linux so every evaluator shares the same flock")
    from .codex_backend import CodexBackend
    from .evaluation import CommandEvaluator
    backend = CodexBackend(config["agent"].get("command"))
    evaluator_class = CommandEvaluator
    if config["evaluator"].get("hold_gpu_through_profile_import"):
        from .release_evaluator import ProfileCommandEvaluator
        evaluator_class = ProfileCommandEvaluator
    return Controller(config, run_dir, backend, evaluator_class(config["evaluator"], config["task"]["shape_ids"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Plan by default; explicit --execute launches")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--execute", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--phase", choices=["all", "search", "finalize"], default="all")
    status = commands.add_parser("status")
    status.add_argument("--run-dir", type=Path, required=True)
    demo = commands.add_parser("demo", help="Run an entirely synthetic CPU fixture")
    demo.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "demo":
        from .synthetic import create_demo
        path = create_demo(args.output)
        config = load_config(path)
        result = make_controller(config, path.parent / "run").run()
    elif args.command == "status":
        state = read_json(args.run_dir / "state.json")
        result = {key: state.get(key) for key in ("status", "used", "active_seconds", "queue_seconds", "wall_seconds", "selected_id", "error", "stop_reason", "updated_unix", "pending_call")}
        result["usage_is_last_durable_checkpoint"] = True
        result.update(candidates=len(state["candidates"]), final_repetitions=len(state["validation"]))
    else:
        config = load_config(args.config)
        if not args.execute:
            result = {**plan(config), "run_dir": str(args.run_dir.resolve()), "resume_requested": args.resume, "phase": args.phase}
        else:
            result = make_controller(config, args.run_dir).run(resume=args.resume, phase=args.phase)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result.get("status") in (None, "complete", "awaiting_validation") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        print(json.dumps({"status": "error", "error": f"{type(error).__name__}: {error}"}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
