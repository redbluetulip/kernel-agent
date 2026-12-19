"""Plan or execute the prepared GDN cached study through the standard batch supervisor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys


SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[2] / "experiment-tools"))

from shape_harness.batch import build_plan, execute_batch, public_plan
from shape_harness.codex_backend import CodexBackend
from shape_harness.config import load_config, plan
from shape_harness.controller import Controller
from shape_harness.evaluation import CommandEvaluator, normalize_result
from shape_harness.storage import atomic_json, canonical_hash, read_json


class ReusingCommandEvaluator(CommandEvaluator):
    """Reuse a settled original search measurement for the identical source in this run."""

    def __init__(self, config, run_dir):
        evaluator = config["evaluator"]
        super().__init__(evaluator, config["task"]["shape_ids"])
        self.run_dir = Path(run_dir).resolve()
        self.config_sha256 = canonical_hash(config)
        self.task_id = config["task"]["id"]
        self.reuse_successful_search = evaluator.get("reuse_successful_search", False)
        if type(self.reuse_successful_search) is not bool:
            raise ValueError("evaluator.reuse_successful_search must be a boolean")

    def _reusable_outcome(self, record_dir):
        try:
            manifest = read_json(record_dir / "source-manifest.json")
            digest = manifest["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                return None
            state = read_json(self.run_dir / "state.json")
            if state["config_sha256"] != self.config_sha256:
                return None
            candidate = next((candidate for candidate in state["candidates"]
                              if candidate["source_sha256"] == digest and candidate["id"] == f"c-{digest}"), None)
            if candidate is None:
                return None
            original_id = candidate["evaluation_id"]
            if not re.fullmatch(r"e[0-9]{6,}", original_id) or original_id == record_dir.name:
                return None
            relative = Path("evaluations") / original_id
            original = next((entry for entry in state["evaluations"] if entry["id"] == original_id), None)
            if (original is None or Path(original["record"]) != relative or original["phase"] != "search"
                    or original["status"] != "ok" or original["all_pass"] is not True
                    or original["duplicate_source"] is not False or original["source_sha256"] != digest
                    or original["candidate_id"] != candidate["id"]):
                return None

            original_dir = self.run_dir / relative
            if original_dir.resolve(strict=True) != original_dir:
                return None
            manifest_file = original_dir / "source-manifest.json"
            outcome_file = original_dir / "outcome.json"
            if (manifest_file.is_symlink() or outcome_file.is_symlink()
                    or read_json(manifest_file) != manifest):
                return None
            outcome_bytes = outcome_file.read_bytes()
            original_outcome = json.loads(outcome_bytes)
            raw = original_outcome["raw_result"]
            status, values, _ = normalize_result(raw, self.shape_ids)
            if (status != "ok" or raw.get("task") != self.task_id or raw.get("synthetic") is True
                    or original_outcome["status"] != "ok" or original_outcome["all_pass"] is not True
                    or original_outcome["returncode"] != 0 or original_outcome["source_sha256"] != digest
                    or original_outcome.get("receipt_reuse") is not None
                    or original_outcome["latencies_us"] != values or original["latencies_us"] != values
                    or candidate["latencies_us"] != values):
                return None
        except (OSError, ValueError, KeyError, TypeError):
            # Missing or inconsistent evidence never qualifies a candidate through reuse.
            return None

        return {"status": "ok", "all_pass": True, "latencies_us": values, "error": None,
                "source_sha256": digest, "raw_result": raw, "queue_seconds": 0.0, "gpu_seconds": 0.0,
                "receipt_reuse": {"evaluation_id": original_id,
                                  "outcome": (relative / "outcome.json").as_posix(),
                                  "outcome_sha256": hashlib.sha256(outcome_bytes).hexdigest(),
                                  "source_manifest_sha256": canonical_hash(manifest)}}

    def evaluate(self, source_dir, record_dir, *, phase="search"):
        if self.reuse_successful_search and phase == "search":
            record = Path(record_dir).absolute()
            expected = self.run_dir / "evaluations" / record.name
            if (record == expected and record.resolve(strict=True) == expected
                    and Path(source_dir).absolute() == record / "source"):
                if not self._execution_lock.acquire(blocking=False):
                    raise RuntimeError("One evaluation at a time per evaluator instance")
                try:
                    result = self._reusable_outcome(record) if not self._cancel.is_set() else None
                    if result is not None and not self._cancel.is_set():
                        for name in ("normalized.json", "outcome.json", "invocation.json", "evaluation.json"):
                            path = record / name
                            if path.exists() or path.is_symlink():
                                raise FileExistsError("Evaluation evidence already exists; use a new record directory")
                        atomic_json(record / "normalized.json", result)
                        return result
                finally:
                    self._execution_lock.release()
        return super().evaluate(source_dir, record_dir, phase=phase)


class CachedRunController(Controller):
    def _finish_evaluation(self, entry, result):
        public = super()._finish_evaluation(entry, result)
        receipt = result.get("receipt_reuse")
        if receipt is not None and public["status"] == "ok" and public["all_pass"] is True:
            return {**public, "reused_evaluation_id": receipt["evaluation_id"]}
        return public


def _validate_cached_config(config):
    evaluator = config["evaluator"]
    expected_script = str(SCRIPT.with_name("justgoal_evaluator_cached.py"))
    if (config["task"]["id"] != "gdn_fwd" or config["agent"]["backend"] != "codex"
            or expected_script not in evaluator["command"]
            or str(SCRIPT) not in evaluator["source_files_sha256"]
            or type(evaluator.get("reuse_successful_search", False)) is not bool):
        raise ValueError("Use a cached GDN configuration created by prepare_gdn_cached.py")


def _job_command(job, frozen_config):
    command = [sys.executable, str(SCRIPT), "run", "--config", str(frozen_config),
               "--run-dir", job["run_dir"], "--phase", job["phase"], "--execute"]
    if job["action"] == "resume" or job["phase"] == "finalize":
        command.append("--resume")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("batch", help="Plan or launch a prepared GDN cached batch")
    batch.add_argument("manifest", type=Path)
    run = commands.add_parser("run", help="Run worker entry point used by the batch supervisor")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--phase", choices=("all", "search", "finalize"), default="all")
    for subparser in (batch, run):
        subparser.add_argument("--resume", action="store_true")
        subparser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "batch":
        batch_plan = build_plan(args.manifest, resume=args.resume)
        for job in batch_plan["jobs"]:
            _validate_cached_config(job["_config"])
        if args.execute:
            result = execute_batch(args.manifest, resume=args.resume, command_factory=_job_command)
        else:
            result = public_plan(batch_plan)
            for output, job in zip(result["jobs"], batch_plan["jobs"]):
                output["reuse_successful_search"] = job["_config"]["evaluator"].get("reuse_successful_search", False)
    else:
        config = load_config(args.config)
        _validate_cached_config(config)
        if args.execute:
            if os.name != "posix" or os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
                raise RuntimeError("Live GPU runs must execute inside HISTORICAL_WSL")
            evaluator = ReusingCommandEvaluator(config, args.run_dir)
            backend = CodexBackend(config["agent"].get("command"))
            result = CachedRunController(config, args.run_dir, backend, evaluator).run(resume=args.resume, phase=args.phase)
        else:
            result = {**plan(config), "run_dir": str(args.run_dir.resolve()), "phase": args.phase,
                      "resume_requested": args.resume,
                      "reuse_successful_search": config["evaluator"].get("reuse_successful_search", False)}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result.get("status") in (None, "complete", "awaiting_validation") else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)
