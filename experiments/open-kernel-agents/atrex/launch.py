#!/path/to/runtime/venv/bin/python
"""Launch an isolated Atrex Legacy campaign or a bounded preparation check."""
from __future__ import annotations
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import traceback
import uuid

from control import Clock, Measurements, lease, read, tool_server, write
from native import BASE, ROOT, NoQualifiedBaseline, launch_request, run_native


NV_RUNTIME = ROOT / "client"
CONTRACT = ROOT / "tasks/contract.json"
RUN_ROOT = BASE / "experiments/open-kernel-agents/atrex"
TASKS = ("dsa_decode_fwd", "gdn_fwd", "moe_fp8_fwd")
FYP_RUN_ID = "fyp31-6h"
_release = None
_release_path = None


def model_settings():
    pinned = _release if _release else read(CONTRACT)
    return {"model": pinned["model"], "effort": pinned["effort"]}


def session_runner(run, *, smoke=False):
    raise RuntimeError("Historical live transport omitted from the public archive")


def auth_home():
    raise RuntimeError("Historical live transport omitted from the public archive")


def owned_toolchain():
    raise RuntimeError("Historical live transport omitted from the public archive")


def model_smoke(evidence):
    raise RuntimeError("Historical live transport omitted from the public archive")


def describe(run, task):
    from evaluator import strict_runtime

    frozen = read(CONTRACT)
    public = frozen["tasks"][task]
    adapter = ("launch.py", "native.py", "control.py", "contract.py", "evaluator.py", "codex_session.py",
               "client/atrex-evaluate", "tasks/contract.json", public["public_task"], public["public_prompt"])
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in adapter}
    command = [str(BASE / "venv/bin/python"), "-B", str(ROOT / "launch.py"), task, "--run-id", run.name]
    if _release_path:
        command.extend(("--fyp-release", str(_release_path)))
        hashes["fyp_release"] = hashlib.sha256(_release_path.read_bytes()).hexdigest()
    return dict(task=task, directory=str(run), shape_count=public["shape_count"], workload_count=public["workload_count"],
                uuid_sha256=public["shape_workload_uuid_sha256"], **model_settings(),
                budget={**frozen["budget"], **({"max_active_seconds": _release["active_seconds"]} if _release else {})},
                gpu_lock=frozen["global_gpu_lock"], initial=public["initialization"],
                search_seeds=frozen["search_seeds"], final_seeds=frozen["final_seeds"], final_repetitions=frozen["final_repetitions"],
                agent="Atrex AKA Legacy LongHorizonCampaign / NativeSession", max_parallel=3, gpu_parallel=1,
                adapter_sha256=hashes, evaluator_runtime=strict_runtime(task),
                command=[*command, "--launch"])


def freeze_final_selection(run, task, measurements, reason):
    path = run / "final-selection.json"
    if path.exists():
        return read(path)
    from control import bundle, git

    canonical = run / "campaign" / f"kernel_opt_{task}_common"
    try:
        head = git(canonical, "rev-parse", "HEAD").decode().strip()
    except subprocess.CalledProcessError as error:
        if (canonical / ".git").exists():
            print(f"Native canonical HEAD is unavailable: {error}", file=sys.stderr)
        head = None
    result = measurements.latest(bundle(canonical, head)) if head else None
    if not result:
        write(run / "final.json", dict(reason=reason, status="no_qualified_candidate", budget=measurements.clock.state()))
        write(run / "state.json", dict(status="no_qualified_candidate", reason=reason))
        return None
    picked = dict(evaluation_id=result["evaluation_id"], source_sha256=result["source_sha256"],
                  search_score=result["performance_score"], native_commit=head, stop_reason=reason)
    write(path, picked)
    return picked


def finalize(run, task, clock, reason):
    from evaluator import EvaluationStopped

    frozen = read(CONTRACT)
    measurements = Measurements(run, task, clock)
    picked = freeze_final_selection(run, task, measurements, reason)
    if picked is None:
        return 1
    from control import bundle as collect, identity

    selected = measurements.root / picked["evaluation_id"] / "source"
    files = collect(selected)
    if identity(files)[0] != picked["source_sha256"]:
        raise RuntimeError("Finalist snapshot no longer matches its eligible search receipt")
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        rep_results = []
        for repeat in range(frozen["final_repetitions"]):
            if stop.is_set() or (run / "STOP").exists():
                return 130
            previous_results = [receipt for receipt in measurements.receipts()
                                if (request := read(measurements.root / receipt["evaluation_id"] / "submission.json"))["phase"] == "final"
                                and request.get("repetition") == repeat and receipt["source_sha256"] == picked["source_sha256"]
                                and not receipt.get("cancelled")]
            if previous_results:
                result = max(previous_results, key=lambda item: item["completed_at"])
            else:
                measurements.stopping = stop
                result = measurements.submit(files, phase="final", repetition=repeat, origin=picked["evaluation_id"])
            if stop.is_set() or (run / "STOP").exists():
                return 130
            rep_results.append(result)
        passed = all(result.get("all_pass") and result.get("performance_score") for result in rep_results)
        write(run / "final.json", dict(status="complete" if passed else "validation_failed", selection=picked,
              evaluation_ids=[result["evaluation_id"] for result in rep_results], budget=clock.state(),
              final_geomean_speedup=math.exp(statistics.mean(math.log(result["performance_score"]) for result in rep_results)) if passed else None))
        write(run / "state.json", dict(status="complete" if passed else "validation_failed", reason=reason))
        return 0 if passed else 1
    except EvaluationStopped:
        if not (stop.is_set() or (run / "STOP").exists()):
            raise
        write(run / "state.json", dict(status="paused", reason="final_validation_stopped"))
        return 130
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def finish_search(run, task, clock, reason, *, search_only):
    if search_only:
        if freeze_final_selection(run, task, Measurements(run, task, clock), reason) is not None:
            write(run / "state.json", dict(status="awaiting_validation", reason=reason))
        return 0
    write(run / "state.json", dict(status="final_validation", reason=reason))
    return finalize(run, task, clock, reason)


def supervisor(run, task, *, search_only=False):
    init = read(run / "run.json")
    clock = Clock(run, init["budget"]["max_active_seconds"])
    if (run / "search-finished.json").exists():
        clock.freeze(previous=True)
        return finish_search(run, task, clock, read(run / "search-finished.json")["reason"], search_only=search_only)
    state = Measurements(run, task, clock)
    runner, environment = session_runner(run)
    os.environ.update(environment)
    os.environ.update(TMPDIR=str(run / "tmp"), XDG_CACHE_HOME=str(run / "cache"))
    for name in ("tmp", "cache"):
        (run / name).mkdir(exist_ok=True)
    interrupted = threading.Event()
    finished = threading.Event()
    reason = {}

    def monitor():
        while not finished.wait(0.2):
            clock.checkpoint()
            if state.cancelled():
                reason["value"] = "requested_stop" if (run / "STOP").exists() else "active_time_budget"
                interrupted.set()
                os.kill(os.getpid(), signal.SIGINT)
                break

    worker = threading.Thread(target=monitor, daemon=True)
    write(run / "state.json", dict(status="search", pid=os.getpid()))
    result = 0
    baseline_failure = None
    with tool_server(run / "ipc", state):
        worker.start()
        try:
            result = run_native(run, task, state, runner)
        except NoQualifiedBaseline as error:
            baseline_failure = str(error)
        except (KeyboardInterrupt, SystemExit):
            if not interrupted.is_set():
                reason["value"] = "interrupted"
        finally:
            finished.set()
            worker.join()
            clock.checkpoint()
    stop = reason.get("value")
    if stop in {"requested_stop", "interrupted"}:
        write(run / "state.json", dict(status="paused", reason=stop))
        return 130
    if stop == "active_time_budget" and state.failed_v0_receipts() and not list(state.receipts(eligible=True)):
        baseline_failure = "Search budget elapsed before any V0 passed the full correctness gate"
    if baseline_failure is not None:
        clock.freeze()
        budget = clock.checkpoint()
        stop = stop or "v0_correctness_gate"
        verdict = dict(status="no_qualified_baseline", reason=stop, detail=baseline_failure,
                       budget=budget, evaluation_ids=[r["evaluation_id"] for r in state.failed_v0_receipts()])
        write(run / "final.json", verdict)
        write(run / "state.json", verdict)
        return 1
    if result and stop != "active_time_budget":
        write(run / "state.json", dict(status="failed", native_exit=result))
        return result
    stop = stop or "native_workflow_exit"
    clock.freeze()
    clock.checkpoint()
    write(run / "search-finished.json", dict(reason=stop))
    return finish_search(run, task, clock, stop, search_only=search_only)


def worker_entry(run, task, resume, *, search_only=False, finalize_only=False):
    from codex_session import _read_auth_snapshot
    from contract import load_contract

    if finalize_only and not (run / "run.json").is_file():
        raise RuntimeError("Finalization requires an existing run with completed search")
    RUN_ROOT.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        stack.enter_context(lease([RUN_ROOT / f"worker-{index}.lock" for index in range(1, 4)]))
        run.mkdir(parents=True, exist_ok=True)
        stack.enter_context(lease([run / "run.lock"]))
        present = (run / "run.json").is_file()
        if (run / "final.json").exists():
            print(f"Run already finalized: {run}")
            return 0
        if finalize_only:
            if not all((run / name).is_file() for name in ("search-finished.json", "final-selection.json")):
                raise RuntimeError("Finalization requires a frozen search and finalist")
        elif present != resume:
            raise RuntimeError("Existing partial run requires --resume; new runs require --launch without --resume")
        recorded = read(run / "run.json") if present else None
        deferred = recorded.get("defer_finalization", False) if recorded is not None else search_only
        if search_only and not deferred:
            raise RuntimeError("Cannot change an existing standalone run to search-only")
        plan = describe(run, task)
        if deferred:
            plan["defer_finalization"] = True
            plan["command"].append("--search-only")
        if recorded is not None and recorded != plan:
            raise RuntimeError("Frozen run configuration changed; refusing resume")
        frozen, public = load_contract()
        if json.loads(json.dumps(frozen)) != read(CONTRACT) or public[task] != read(ROOT / "tasks" / task / "task.json"):
            raise RuntimeError("Staged Atrex task differs from the original frozen experiment contract")
        if not (run / "search-finished.json").exists():
            _read_auth_snapshot(auth_home(), 44100)
        if not present:
            write(run / "run.json", plan)
        (run / "STOP").unlink(missing_ok=True)
        with (run / "supervisor.log").open("a", encoding="utf-8", buffering=1) as log:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                return supervisor(run, task, search_only=deferred and not finalize_only)
            except Exception:
                traceback.print_exc()
                write(run / "state.json", dict(status="failed", error="See supervisor.log"))
                return 1


def main():
    global _release, _release_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASKS, "model-smoke"))
    parser.add_argument("--run-id", default="r1")
    parser.add_argument("--fyp-release", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--launch", action="store_true")
    action.add_argument("--resume", action="store_true")
    action.add_argument("--finalize", action="store_true", help="Validate a sealed run after the search barrier")
    action.add_argument("--stop", action="store_true")
    action.add_argument("--native-preflight", action="store_true")
    action.add_argument("--model-smoke", action="store_true")
    parser.add_argument("--search-only", action="store_true", help="Freeze the finalist without running final repetitions")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", args.run_id):
        parser.error("Invalid run identifier")
    if bool(args.fyp_release) != (args.run_id == FYP_RUN_ID):
        parser.error("The FYP release applies only to the fyp31-6h run ID")
    if args.fyp_release:
        from evaluator import configure_release

        _release_path = args.fyp_release.resolve()
        _release = configure_release(_release_path)
        if _release["active_seconds"] != 21600:
            parser.error("FYP 3.1 requires 21,600 effective seconds")
    if args.search_only and not (args.launch or args.resume):
        parser.error("--search-only requires --launch or --resume")
    owned_toolchain()
    if args.task == "model-smoke":
        if not args.model_smoke:
            parser.error("The model smoke requires --model-smoke")
        return model_smoke(RUN_ROOT / "smoke" / f"model-{args.run_id}")
    if args.model_smoke:
        parser.error("Use model-smoke --model-smoke")
    run = RUN_ROOT / "runs" / args.task / args.run_id
    if args.native_preflight:
        evidence = RUN_ROOT / "smoke" / f"native-{args.task}-{uuid.uuid4().hex[:8]}"
        evidence.mkdir(parents=True)
        measurements = Measurements(evidence, args.task, None)
        print(evidence)
        return run_native(evidence, args.task, measurements, lambda *a, **k: (_ for _ in ()).throw(AssertionError("Preflight tried model execution")), preflight=True)
    if args.stop:
        if not (run / "run.json").exists() or (run / "final.json").exists():
            raise RuntimeError("Expected an existing unfinished run")
        (run / "STOP").touch()
        return 0
    if args.launch or args.resume or args.finalize:
        print(f"Atrex status and logs: {run}", flush=True)
        return worker_entry(run, args.task, args.resume, search_only=args.search_only, finalize_only=args.finalize)
    print(json.dumps(describe(run, args.task), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"Atrex: {error}", file=sys.stderr)
        raise SystemExit(1) from None
