"""At most three independent harness runs; default invocation only prints a plan."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
import uuid

from .config import load_config
from .controller import usage_counts
from .evaluation import _ProcessTree
from .storage import RunLock, atomic_json, bundle_hash, canonical_hash, read_json


def _inside(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Evidence path leaves its run directory")
    return path


def verify_selection(run_dir: Path, config: dict, state: dict) -> tuple[str, str]:
    """Verify the frozen search selection before crossing the batch barrier."""
    expected = canonical_hash(config)
    if state.get("config_sha256") != expected:
        raise RuntimeError("Run configuration fingerprint mismatch")
    if canonical_hash(read_json(run_dir / "config.json")) != expected:
        raise RuntimeError("Run's frozen configuration changed")
    selection = read_json(run_dir / "selection.json")
    candidate = selection.get("candidate", {})
    ident = state.get("selected_id")
    digest = candidate.get("source_sha256")
    if (not ident or candidate.get("id") != ident
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or selection.get("selected_before_final_validation") is not True):
        raise RuntimeError("Run is missing consistent frozen-selection evidence")
    if bundle_hash(run_dir / "selected/source") != digest:
        raise RuntimeError("Selected source bundle changed after completion")
    if bundle_hash(_inside(run_dir, candidate["source_dir"])) != digest:
        raise RuntimeError("Selected candidate archive changed after completion")
    if (state.get("pending_call") or state.get("pending_evaluations")
            or any(check["status"] == "running" for check in state.get("checks", []))):
        raise RuntimeError("Selected run still contains pending work")
    return ident, digest


def verify_search_complete(run_dir: Path, config: dict, state: dict) -> None:
    if state.get("status") != "awaiting_validation":
        raise RuntimeError("Search phase did not stop at the final-validation barrier")
    verify_selection(run_dir, config, state)


def verify_complete(run_dir: Path, config: dict, state: dict) -> None:
    """Skip only independently validated runs with intact selected-source evidence."""
    if state.get("status") != "complete":
        raise RuntimeError("Run is not complete")
    ident, digest = verify_selection(run_dir, config, state)
    final = read_json(run_dir / "final.json")
    if (final.get("selected_id") != ident or final.get("source_sha256") != digest
            or final.get("all_final_repetitions_pass") is not True):
        raise RuntimeError("Completed run is missing consistent final-selection evidence")
    synthetic = config["agent"]["backend"] == "synthetic"
    if final.get("synthetic") is not synthetic:
        raise RuntimeError("Completed evidence has a different execution mode")
    validations = state.get("validation", [])
    if len(validations) != config["validation"]["repetitions"]:
        raise RuntimeError("Completed run does not contain all scheduled final repetitions")
    shapes = set(config["task"]["shape_ids"])
    for record in validations:
        if record.get("phase") != "final" or record.get("all_pass") is not True or record.get("source_sha256") != digest:
            raise RuntimeError("Final validation record is inconsistent")
        path = _inside(run_dir, record["record"])
        outcome = read_json(path / "outcome.json")
        latencies = outcome.get("latencies_us", {})
        if (outcome.get("status") != "ok" or outcome.get("all_pass") is not True
                or outcome.get("source_sha256") != digest or set(latencies) != shapes
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
                       for v in latencies.values()) or bundle_hash(path / "source") != digest):
            raise RuntimeError("Final validation evidence is incomplete or changed")


def candidate_failure(root, config, state):
    """Verify a terminal cold-start result so independent runs can finish."""
    status = state.get("status")
    if not config.get("initialization", {}).get("from_scratch") or status not in {"no_valid_candidate", "validation_failed"}:
        return None
    expected = canonical_hash(config)
    if state.get("config_sha256") != expected or canonical_hash(read_json(root / "config.json")) != expected:
        raise RuntimeError("Terminal result configuration changed")
    if (state.get("pending_call") or state.get("pending_evaluations") or state.get("postprocess_pending")
            or any(check["status"] == "running" for check in state.get("checks", []))):
        raise RuntimeError("Terminal result still has unsettled work")
    final = read_json(root / "final.json")
    if (final.get("all_final_repetitions_pass") is not False or final.get("final_geomean_speedup") is not None
            or final.get("synthetic") is not (config["agent"]["backend"] == "synthetic")):
        raise RuntimeError("Inconsistent terminal result")
    if status == "no_valid_candidate":
        if (state.get("selected_id") or final.get("selected_id") or final.get("source_sha256")
                or state["candidates"] or state["validation"] or final.get("status") != status
                or not state.get("stop_reason") or final.get("stop_reason") != state["stop_reason"]
                or final.get("used") != state["used"]
                or any(record.get("all_pass") for record in state["evaluations"])):
            raise RuntimeError("Inconsistent empty candidate archive")
    else:
        ident, digest = verify_selection(root, config, state)
        records = state["validation"]
        if (final.get("selected_id") != ident or final.get("source_sha256") != digest
                or len(records) != config["validation"]["repetitions"] or all(r.get("all_pass") for r in records)):
            raise RuntimeError("Missing failed final-validation evidence")
        for record in records:
            directory = _inside(root, record["record"])
            outcome = read_json(directory / "outcome.json")
            if (record.get("phase") != "final" or outcome.get("source_sha256") != digest
                    or record.get("all_pass") is not outcome.get("all_pass") or bundle_hash(directory / "source") != digest):
                raise RuntimeError("Inconsistent final-validation evidence")
    return status


def _state_action(root, config, resume):
    state_path = root / "state.json"
    if not state_path.exists():
        if root.exists() and any(p.name != "controller.lock" for p in root.iterdir()):
            raise RuntimeError(f"Untracked partial run must be inspected before scheduling: {root}")
        return "new"
    state = read_json(state_path)
    if state.get("config_sha256") != canonical_hash(config):
        raise RuntimeError(f"Run configuration/initial sources changed: {root}")
    if state.get("status") == "complete":
        verify_complete(root, config, state)
        return "completed_skipped"
    terminal = candidate_failure(root, config, state)
    if terminal:
        return terminal
    if state.get("status") == "awaiting_validation":
        verify_search_complete(root, config, state)
        return "awaiting_validation"
    if not resume:
        raise RuntimeError(f"Partial run requires explicit --resume: {root}")
    pending = state.get("pending_call")
    if pending:
        result = _inside(root, pending["record"]) / "agent-result.json"
        if not result.exists():
            raise RuntimeError(f"Unknown-cost agent invocation requires trace recovery before --resume: {root}")
        usage_counts(read_json(result))  # Preserve Controller's fail-closed accounting contract.
    return "resume"


def build_plan(manifest_path: Path, *, resume=False):
    """Read-only: validates configs and completion evidence without creating locks."""
    manifest_path = Path(manifest_path).resolve(strict=True)
    manifest = read_json(manifest_path)
    workers = manifest.get("workers", 3)
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("workers must be an integer from 1 to 3")
    entries = manifest.get("jobs")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest needs a nonempty jobs list")
    jobs, names, roots, live_locks = [], set(), [], set()
    for entry in entries:
        ident = entry.get("id")
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", ident) or ident in names:
            raise ValueError("Job IDs must be unique safe identifiers")
        names.add(ident)
        config_path = (manifest_path.parent / entry["config"]).resolve(strict=True)
        run_dir = (manifest_path.parent / entry["run_dir"]).resolve()
        if any(run_dir == other or run_dir.is_relative_to(other) or other.is_relative_to(run_dir) for other in roots):
            raise ValueError("Run directories must be distinct and must not contain one another")
        roots.append(run_dir)
        config = load_config(config_path)
        live = config["agent"]["backend"] == "codex"
        if live:
            live_locks.add(os.path.normcase(str(Path(config["evaluator"]["global_gpu_lock"]).resolve())))
        jobs.append({"id": ident, "config": str(config_path), "run_dir": str(run_dir),
                     "config_sha256": canonical_hash(config), "live": live,
                     "action": _state_action(run_dir, config, resume), "_config": config})
    if len(live_locks) > 1:
        raise ValueError("Every live job must share the same canonical global_gpu_lock")
    state_dir = manifest_path.parent / (manifest_path.stem + ".batch")
    if any(state_dir == root or state_dir.is_relative_to(root) or root.is_relative_to(state_dir) for root in roots):
        raise ValueError("Batch supervision directory must be separate from run directories")
    definition = {"workers": workers,
                  "jobs": [{k: job[k] for k in ("id", "config", "run_dir", "config_sha256", "live")} for job in jobs]}
    return {"execute": False, "manifest": str(manifest_path), "state_dir": str(state_dir),
            "model_workers": workers, "gpu_workers": 1, "gpu_queue_excluded_from_active_budget": True,
            "final_validation_barrier": "all_selected_searches_then_serial_final_validation",
            "global_gpu_lock": next(iter(live_locks), None), "definition_sha256": canonical_hash(definition),
            "definition": definition, "jobs": jobs}


def public_plan(plan):
    return {**{k: v for k, v in plan.items() if k not in {"jobs", "definition"}},
            "jobs": [{k: v for k, v in job.items() if not k.startswith("_")} for job in plan["jobs"]]}


def _command(job, frozen_config):
    command = [sys.executable, "-m", "shape_harness", "run", "--config", str(frozen_config),
               "--run-dir", job["run_dir"], "--execute", "--phase", job["phase"]]
    if job["action"] == "resume" or job["phase"] == "finalize":
        command.append("--resume")
    return command


def _process_identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rindex(")") + 2:].split()
        return int(fields[1]), fields[19]  # PPID, starttime: avoid signalling a reused PID.
    except (OSError, ValueError, IndexError):
        return None


def _descendants(pid):
    if os.name != "posix" or not Path("/proc").exists():
        return {}
    entries = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = _process_identity(int(path.name))
            if identity:
                entries[int(path.name)] = identity
    found, parents = {}, {pid}
    while True:
        children = {child for child, (parent, _) in entries.items() if parent in parents and child not in found}
        if not children:
            break
        found.update({child: entries[child][1] for child in children})
        parents = children
    return found


def _drain(active, grace):
    # Model and evaluator backends own separate process groups. Remember nested
    # descendants before interrupting their controller so force cleanup includes
    # those groups if graceful shutdown fails.
    descendants = {}
    for item in active.values():
        proc = item["tree"].proc
        descendants.update(_descendants(proc.pid))
        if proc.poll() is not None:
            continue
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(proc.pid, signal.SIGINT)
        except (OSError, ProcessLookupError):
            pass
    deadline = time.monotonic() + grace
    while any(item["tree"].proc.poll() is None for item in active.values()) and time.monotonic() < deadline:
        for item in active.values():
            if item["tree"].proc.poll() is None:
                descendants.update(_descendants(item["tree"].proc.pid))
        time.sleep(0.05)
    if os.name == "posix":
        for pid, starttime in descendants.items():
            current = _process_identity(pid)
            if current is not None and current[1] == starttime:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    for item in active.values():
        item["tree"].close()


def execute_batch(manifest_path: Path, *, resume=False, command_factory=None,
                  poll_seconds=0.1, interrupt_grace=10.0):
    """Run real CLI subprocesses; command_factory is an internal CPU-test seam."""
    initial = build_plan(manifest_path, resume=resume)
    state_dir = Path(initial["state_dir"])
    with RunLock(state_dir / "supervisor.lock"):
        plan = build_plan(manifest_path, resume=resume)
        if any(job["live"] for job in plan["jobs"]):
            if os.name != "posix" or os.environ.get("WSL_DISTRO_NAME") != "Ubuntu-D":
                raise RuntimeError("Live batches must execute inside the migrated Ubuntu-D WSL distribution")
        definition_path = state_dir / "definition.json"
        if definition_path.exists():
            if canonical_hash(read_json(definition_path)) != plan["definition_sha256"]:
                raise RuntimeError("Batch definition/configuration changed; use a separate manifest name")
        else:
            atomic_json(definition_path, plan["definition"])
        ident = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:10]
        attempt = state_dir / "attempts" / ident
        attempt.mkdir(parents=True, exist_ok=False)
        (attempt / "logs").mkdir()
        frozen = attempt / "configs"
        frozen.mkdir()
        atomic_json(attempt / "launch.json", {**public_plan(plan), "execute": True, "resume": resume, "pid": os.getpid()})
        atomic_json(state_dir / "latest.json", {"attempt": str(attempt.relative_to(state_dir)), "started_unix": time.time()})
        pending = []
        candidate_failures = {job["id"]: job["action"] for job in plan["jobs"]
                              if job["action"] in {"no_valid_candidate", "validation_failed"}}
        remaining = [job for job in plan["jobs"] if job["id"] not in candidate_failures and job["action"] != "completed_skipped"]
        searches = [job for job in remaining if job["action"] != "awaiting_validation"]
        validations = list(remaining)
        skipped = [job["id"] for job in plan["jobs"] if job["action"] == "completed_skipped"]
        search_skipped = [job["id"] for job in plan["jobs"] if job["action"] == "awaiting_validation"]
        active, finished, failed = {}, {}, {}
        searched = {}
        state = {"status": "running", "attempt": ident, "pid": os.getpid(),
                 "model_workers": plan["model_workers"], "gpu_workers": 1,
                 "gpu_queue_excluded_from_active_budget": True,
                 "final_validation_barrier": "all_selected_searches_then_serial_final_validation",
                 "phase": "search", "search_skipped": search_skipped,
                 "completed_skipped": skipped, "started_unix": time.time()}

        def update(event=None):
            progress = {}
            for item in active.values():
                job = item["job"]
                path = Path(job["run_dir"]) / "state.json"
                if path.exists():
                    try:
                        child = read_json(path)
                        progress[job["id"]] = {k: child.get(k) for k in ("status", "active_seconds", "queue_seconds", "used")}
                    except (OSError, ValueError):
                        progress[job["id"]] = {"status": "state_unavailable"}
            state.update(updated_unix=time.time(), pending=[job["id"] for job in pending],
                         running={key: item["tree"].proc.pid for key, item in active.items()},
                         finished=finished, searched=searched, failed=failed, progress=progress,
                         candidate_failures=candidate_failures,
                         validation_pending=[job["id"] for job in validations
                                             if job["id"] not in finished and job["id"] not in candidate_failures])
            atomic_json(attempt / "status.json", state)
            if event:
                with (attempt / "events.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"at": time.time(), **event}, ensure_ascii=False) + "\n")

        try:
            update({"type": "batch_started"})
            for phase, jobs in (("search", searches), ("finalize", validations)):
                if failed:
                    break
                # No final evaluation can start until every selected search has
                # exited successfully and its frozen selection was verified.
                state["phase"] = phase
                pending = [{**job, "phase": phase} for job in jobs if job["id"] not in candidate_failures]
                concurrency = plan["model_workers"] if phase == "search" else 1
                update({"type": "phase_started", "phase": phase, "workers": concurrency})
                while pending or active:
                    # Observe failures before dispatching new work.
                    for job_id, item in list(active.items()):
                        code = item["tree"].proc.poll()
                        if code is None:
                            continue
                        item["tree"].close()
                        item["log"].close()
                        del active[job_id]
                        evidence_error = None
                        child_state = {}
                        job = item["job"]
                        root = Path(job["run_dir"])
                        terminal = None
                        if code == 0 or (code == 1 and job["_config"]["initialization"].get("from_scratch")):
                            try:
                                child_state = read_json(root / "state.json")
                                if code == 1:
                                    terminal = candidate_failure(root, job["_config"], child_state)
                                    expected = "no_valid_candidate" if phase == "search" else "validation_failed"
                                    if terminal != expected:
                                        raise RuntimeError("Process failed without a verified candidate outcome")
                                else:
                                    verify = verify_search_complete if phase == "search" else verify_complete
                                    verify(root, job["_config"], child_state)
                            except Exception as error:
                                evidence_error = str(error)
                        record = {"returncode": code, "finished_unix": time.time(), "evidence_error": evidence_error,
                                  "phase": phase, "queue_seconds": child_state.get("queue_seconds"),
                                  "active_seconds": child_state.get("active_seconds")}
                        target = searched if phase == "search" else finished
                        if terminal and evidence_error is None:
                            candidate_failures[job_id] = terminal
                            record["candidate_outcome"] = terminal
                        elif code == 0 and evidence_error is None:
                            target[job_id] = record
                        else:
                            failed[job_id] = record
                        update({"type": "job_finished", "id": job_id, **record})
                    while pending and len(active) < concurrency and not failed:
                        job = pending.pop(0)
                        frozen_config = frozen / (job["id"] + ".json")
                        if not frozen_config.exists():
                            atomic_json(frozen_config, job["_config"])
                        if canonical_hash(load_config(frozen_config)) != job["config_sha256"]:
                            raise RuntimeError("Frozen configuration is not idempotent or initial source changed")
                        command = (command_factory or _command)(job, frozen_config)
                        log = (attempt / "logs" / (job["id"] + "." + phase + ".log")).open("xb")
                        try:
                            tree = _ProcessTree(command, str(Path(__file__).resolve().parent.parent), log)
                        except BaseException:
                            log.close()
                            raise
                        active[job["id"]] = {"job": job, "tree": tree, "log": log}
                        update({"type": "job_started", "phase": phase, "id": job["id"], "pid": tree.proc.pid,
                                "resume": job["action"] == "resume" or phase == "finalize"})
                    if failed and not active:
                        break
                    if pending or active:
                        time.sleep(poll_seconds)
                        update()
            state["status"] = "failed" if failed else "complete"
            update({"type": "batch_finished", "status": state["status"]})
            return {**state, "attempt_dir": str(attempt)}
        except BaseException as error:
            state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            state["error"] = f"{type(error).__name__}: {error}"
            try:
                _drain(active, interrupt_grace)
            finally:
                for item in active.values():
                    item["log"].close()
                state["interrupted_jobs"] = list(active)
                active.clear()
                update({"type": "batch_aborted", "error": state["error"]})
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        if not args.execute:
            print(json.dumps(public_plan(build_plan(args.manifest, resume=args.resume)), indent=2, ensure_ascii=False))
            return 0
        result = execute_batch(args.manifest, resume=args.resume)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["status"] == "complete" else 1
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
