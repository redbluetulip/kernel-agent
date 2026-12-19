"""Trusted Atrex adapter for the frozen JustGoal evaluator in HISTORICAL_WSL."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import runpy
import signal
import stat
import statistics
import subprocess
import time


LAB = Path("/path/to/runtime")
EXPERIMENTS = Path("/path/to/project/experiments")
WSL_PROJECT = LAB / "experiments/open-kernel-agents/atrex"
EVALUATOR_ROOT = EXPERIMENTS / "shape-harness-vs-serial"
DEPLOYMENT_MANIFEST = Path(__file__).resolve().with_name("manifest.json")
ROUTE_HELPER = "justgoal_cached_routes.py"
PREPARED = EVALUATOR_ROOT / "prepared-justgoal-gpu-efficiency"
QUALIFICATION = EXPERIMENTS / "justgoal-shape-qualification"
GPU_LOCK = LAB / "experiments/local-justgoal-fixed-eval-20261103/gpu.lock"
PYTHON = LAB / "venv/bin/python"
NCU = Path("/opt/nvidia/nsight-compute/2024.3.2/ncu")
SEARCH_SEEDS = (0, 1, 2)
FINAL_SEEDS = (101, 102, 103)
FINAL_REPETITIONS = 3
SAMPLES = 20
POLL_SECONDS = 0.025
SMOKE_CASES = {
    "dsa_decode_fwd": ("t1_p8462", "0c23b10c7b7645719517828c12eaa1d2"),
    "gdn_fwd": ("t6_n1", "77daf91d-0660-4c4b-8c32-336a69281cd9"),
    "moe_fp8_fwd": ("t1", "e05c6c03-5603-4a1c-b34c-dcce0ecaeea4"),
}
_ENTRYPOINTS = {"kernel.py", "candidate.py"}
_release_runtime = None


def configure_release(path):
    global _release_runtime
    release = _json(path)
    _release_runtime = (path.parent / "evaluator-runtime", path, release["active_seconds"])
    return release


class EvaluationStopped(RuntimeError):
    """A trusted timeout or external stop interrupted the evaluator."""


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _regular(path):
    return stat.S_ISREG(path.lstat().st_mode)


def strict_runtime(task, *, evaluator_root=None, manifest=None):
    """Verify the formal cache deployment without loading Torch or invoking CUDA."""
    root, pinned, _ = _release_runtime or (EVALUATOR_ROOT, DEPLOYMENT_MANIFEST, None)
    evaluator_root = Path(evaluator_root or root)
    manifest = manifest or pinned
    experiment = _json(Path(manifest))["experiment"]
    expected = experiment["trusted_evaluator_files_sha256"]
    if not isinstance(expected, dict) or ROUTE_HELPER not in expected:
        raise ValueError("Strict evaluator deployment must pin the common route helper")
    for name, digest in expected.items():
        if PurePosixPath(name).name != name or "\\" in name or not name.endswith(".py"):
            raise ValueError(f"Invalid trusted evaluator file: {name!r}")
        path = evaluator_root / name
        if not _regular(path) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Trusted evaluator runtime hash differs: {path}")
    helper = runpy.run_path(str(evaluator_root / ROUTE_HELPER))
    runtime_files = helper["strict_runtime_files"]()
    if len(runtime_files) != len(expected) or set(runtime_files) != set(expected):
        raise ValueError("Trusted evaluator file list differs from the shared route")
    routes = {}
    declared = experiment["trusted_evaluators"][task]
    for phase in ("search", "final"):
        name, args = helper["strict_evaluator_args"](task, phase)
        if name != declared or name not in expected:
            raise ValueError(f"Trusted evaluator route differs for {task}/{phase}")
        routes[phase] = [name, *args]
    return {"files_sha256": expected, "routes": routes}


def _candidate(candidate):
    candidate = Path(candidate).absolute()
    if candidate.is_dir() and not candidate.is_symlink():
        entries = [candidate / name for name in _ENTRYPOINTS if (candidate / name).exists()]
        if len(entries) != 1:
            raise ValueError("Candidate snapshot requires exactly one kernel.py or candidate.py entry")
        candidate = entries[0]
    if candidate.name not in _ENTRYPOINTS or not _regular(candidate) or candidate.parent.is_symlink():
        raise ValueError("Candidate must be a regular entry file in a source-only snapshot")
    return candidate


def stage_candidate(files, directory):
    """Materialize an already-pinned native source map without exposing its workspace."""
    directory = Path(directory)
    if sum(name in files for name in _ENTRYPOINTS) != 1:
        raise ValueError("Candidate source map needs exactly one kernel.py or candidate.py")
    total_size = 0
    for name, content in files.items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or relative.as_posix() != name or "\\" in name
                or not relative.parts or ".." in relative.parts or not isinstance(content, bytes)
                or len(content) > 16 * 1024**2):
            raise ValueError(f"Invalid candidate source file: {name!r}")
        total_size += len(content)
    if len(files) > 4096 or total_size > 64 * 1024**2:
        raise ValueError("Candidate source exceeds snapshot limits")
    directory.mkdir(mode=0o700)
    for name, content in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(content)
    return _candidate(directory)


def _cases(task, mode, phase, shape, workload, prepared=PREPARED):
    if task not in SMOKE_CASES or phase not in {"search", "final", "smoke"}:
        raise ValueError("Unknown frozen task or evaluation phase")
    config = _json(prepared / "configs" / f"{task}-serial-r1.json")
    contract = config["task"]
    if (tuple(config["evaluator"]["search_seeds"]) != SEARCH_SEEDS
            or tuple(config["evaluator"]["final_seeds"]) != FINAL_SEEDS
            or config["validation"]["repetitions"] != FINAL_REPETITIONS
            or config["evaluator"]["global_gpu_lock"] != GPU_LOCK.as_posix()):
        raise ValueError("Frozen evaluator settings changed")
    if mode == "evaluate":
        if phase == "smoke":
            if (shape, workload) != SMOKE_CASES[task] or contract["workloads"][shape] != [workload]:
                raise ValueError("Smoke requires the assigned singleton shape and workload UUID")
            return {shape: [workload]}, (0,), contract
        if shape is not None or workload is not None:
            raise ValueError("Search and final evaluation require the full task")
        seeds = FINAL_SEEDS if phase == "final" else SEARCH_SEEDS
        return {key: contract["workloads"][key] for key in contract["shape_ids"]}, seeds, contract
    if mode not in {"check", "profile"} or phase == "final" or shape not in contract["shape_ids"]:
        raise ValueError("Check and Profile require one assigned Shape")
    assigned = contract["workloads"][shape]
    if phase == "smoke" and (shape != SMOKE_CASES[task][0] or assigned != [SMOKE_CASES[task][1]]):
        raise ValueError("Smoke requires the assigned singleton shape")
    if workload is not None:
        if mode != "check" or workload not in assigned:
            raise ValueError("Only Check accepts an assigned workload UUID")
        assigned = [workload]
    return {shape: assigned}, (0,) if mode == "check" or phase == "smoke" else SEARCH_SEEDS, contract


def plan(task, candidate, output, *, mode="evaluate", phase="search", shape=None, workload=None,
         profile_report=None, prepared=PREPARED, qualification=QUALIFICATION,
         evaluator_root=None, manifest=None):
    """Expand the exact trusted invocation. This function uses neither GPU nor Codex."""
    cases, seeds, contract = _cases(task, mode, phase, shape, workload, prepared)
    output = Path(output).absolute()
    directory = output.parent
    runtime = None if phase == "smoke" else strict_runtime(task, evaluator_root=evaluator_root, manifest=manifest)
    evaluator_root = evaluator_root or (_release_runtime[0] if _release_runtime and runtime else EVALUATOR_ROOT)
    evaluator, *route_args = runtime["routes"][phase] if runtime else ["justgoal_evaluator_prepared.py"]
    argv = [
        str(PYTHON), "-B", str(Path(evaluator_root) / evaluator),
        "--mode", mode, "--task", task, "--candidate", str(Path(candidate).absolute()),
        "--shapes", ",".join(cases), "--seeds", ",".join(map(str, seeds)),
        "--output", str(output), "--reference-file", str(prepared / "reference-workload-us.json"),
        "--qualification-root", str(qualification), "--gpu-ready", str(directory / "gpu-ready"),
        "--gpu-permit", str(directory / "gpu-permit"), *route_args,
    ]
    if mode == "check" and workload is not None:
        argv.extend(("--workload", workload))
    result = {"task": task, "mode": mode, "phase": phase, "seeds": seeds,
              "workloads": cases, "gpu_lock": str(GPU_LOCK), "argv": argv}
    if runtime:
        result["evaluator_runtime_sha256"] = runtime["files_sha256"]
    if mode == "profile":
        report = Path(profile_report).absolute() if profile_report else directory / "profile.ncu-rep"
        if report.parent != directory or report.suffix != ".ncu-rep":
            raise ValueError("NCU report must be next to the trusted evaluator JSON")
        argv.extend(("--ncu", str(NCU), "--ncu-launch-cap", "8", "--ncu-report", str(report)))
        result["profile_report"] = str(report)
        result["import_argv"] = [str(NCU), "--import", str(report), "--csv", "--page", "details"]
    return result, contract


def _check_stop(cancelled, deadline=None):
    if cancelled is not None and cancelled():
        raise EvaluationStopped("Evaluation stopped by the run controller")
    if deadline is not None and time.monotonic() >= deadline:
        raise EvaluationStopped("Evaluation exhausted its active-time limit")


def _await(process, cancelled, deadline, ready=None):
    while True:
        _check_stop(cancelled, deadline)
        if ready is not None and ready.is_file():
            return None
        if (code := process.poll()) is not None:
            return code
        time.sleep(POLL_SECONDS)


def _stop_group(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def _spawn(argv, *, log, env, lock_fd, stdout=None, cwd):
    # The shared lock description is inherited by the trusted process. If the
    # controller disappears, an already-permitted process continues to hold it.
    return subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=log if stdout is None else stdout, stderr=log,
                            start_new_session=True, pass_fds=(lock_fd,))


def _environment(directory):
    temp = directory / "private-tmp"
    temp.mkdir(mode=0o700)
    values = {key: os.environ[key] for key in ("LANG", "LC_ALL", "WSL_DISTRO_NAME") if key in os.environ}
    values.update(
        PATH=f"{PYTHON.parent}:/usr/local/cuda-12.6/bin:{NCU.parent}:/usr/bin:/bin:/usr/lib/wsl/lib",
        LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.6/lib64",
        CUDA_HOME="/usr/local/cuda-12.6", CUDA_VISIBLE_DEVICES="0",
        HOME=str(temp), TMPDIR=str(temp), XDG_CACHE_HOME=str(temp / "cache"),
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
    )
    return values


def _acquire(lock_fd, process, record, cancelled, queue_state):
    import fcntl

    waiting_since = None
    try:
        while True:
            _check_stop(cancelled)
            if process.poll() is not None:
                raise RuntimeError("Prepared evaluator exited while awaiting GPU permission")
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return time.monotonic()
            except BlockingIOError:
                if waiting_since is None:
                    waiting_since = time.monotonic()
                    if queue_state is not None:
                        queue_state(True, waiting_since)
                time.sleep(POLL_SECONDS)
    finally:
        if waiting_since is not None:
            stopped_waiting_at = time.monotonic()
            record["queue_seconds"] = stopped_waiting_at - waiting_since
            if queue_state is not None:
                queue_state(False, stopped_waiting_at)


def _profile_metrics(path):
    if not _regular(path) or not 0 < path.stat().st_size <= 32 * 1024**2:
        raise ValueError("Invalid NCU CSV export")
    fields = {"Compute (SM) Throughput": "compute_sol_pct", "Memory Throughput": "memory_sol_pct",
              "Achieved Occupancy": "achieved_occupancy_pct", "Registers Per Thread": "registers_per_thread"}
    kernels = {}
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        rows = csv.reader(stream)
        expected = {"Kernel Name", "ID", "Metric Name", "Metric Unit", "Metric Value"}
        for row in rows:
            if expected <= set(row):
                break
        else:
            raise ValueError("NCU did not export metric columns")
        names = row
        for cells in rows:
            item = dict(zip(names, cells))
            name, identifier = item.get("Kernel Name"), item.get("ID")
            metric, value = item.get("Metric Name"), item.get("Metric Value")
            if not all((name, identifier, metric, value)):
                continue
            kernel = kernels.setdefault(identifier, {"name": name})
            try:
                number = float(value.replace(",", ""))
            except ValueError:
                continue
            if not math.isfinite(number):
                continue
            if metric in fields:
                kernel[fields[metric]] = number
            if metric == "Duration":
                scale = {"nsecond": .001, "ns": .001, "usecond": 1, "us": 1,
                         "msecond": 1000, "ms": 1000}.get(item["Metric Unit"])
                if scale is not None:
                    kernel["duration_us"] = number * scale
    if not kernels:
        raise ValueError("NCU did not export metric rows")
    return list(kernels.values())


def _positive(value):
    return type(value) in {float, int} and math.isfinite(value) and value > 0


def _geomean(values):
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _agrees(actual, expected):
    return _positive(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=0)


def validate_result(raw, invocation, contract):
    """Admit exactly the intended UUID/seed coverage and original speedup."""
    cases, seeds = invocation["workloads"], invocation["seeds"]
    if (raw["task"] != invocation["task"] or raw["mode"] != invocation["mode"]
            or set(raw["shapes"]) != set(cases) or type(raw["all_pass"]) is not bool):
        raise ValueError("Evaluator returned the wrong task, mode or Shape set")
    timing = invocation["mode"] == "evaluate"
    shape_scores = {}
    for shape, uuids in cases.items():
        row = raw["shapes"][shape]
        workloads = row["workloads"]
        if row["shape"] != shape or set(workloads) != set(uuids):
            raise ValueError(f"Evaluator returned the wrong workload UUIDs for {shape}")
        if row["all_pass"] is not all(case["all_pass"] is True for case in workloads.values()):
            raise ValueError(f"Evaluator returned an inconsistent Shape verdict for {shape}")
        medians, ratios = [], []
        for uuid, case in workloads.items():
            if case["all_pass"] is not True:
                continue
            checks = case["checks"]
            if (tuple(check["seed"] for check in checks) != tuple(seeds)
                    or any(check["all_pass"] is not True or check["inputs_unchanged"] is not True
                           for check in checks)):
                raise ValueError(f"Incomplete passing correctness checks for {uuid}")
            if timing:
                candidate = case["candidate"]
                samples = candidate["samples_us"]
                frozen = contract["reference_workload_us"][uuid]
                if len(samples) != SAMPLES or not all(map(_positive, samples)):
                    raise ValueError(f"Invalid timing samples for {uuid}")
                median = statistics.median(samples)
                if (not _agrees(candidate["median_us"], median)
                        or not _agrees(case["reference"]["median_us"], frozen)
                        or not _agrees(case["speedup"], frozen / median)):
                    raise ValueError(f"Invalid frozen-reference timing for {uuid}")
                medians.append(median)
                ratios.append(frozen / median)
        if timing and row["all_pass"]:
            shape_scores[shape] = _geomean(ratios)
            if (not _agrees(row["candidate"]["median_us"], _geomean(medians))
                    or not _agrees(row["speedup"], shape_scores[shape])):
                raise ValueError(f"Invalid Shape aggregation for {shape}")
    if raw["all_pass"] is not all(row["all_pass"] is True for row in raw["shapes"].values()):
        raise ValueError("Evaluator returned an inconsistent task verdict")
    if timing and raw["all_pass"]:
        score = _geomean(shape_scores.values())
        if not _agrees(raw["speedup"], score) or not _agrees(raw["min_shape_speedup"], min(shape_scores.values())):
            raise ValueError("Invalid uniform geometric-mean task score")
        if invocation["phase"] != "smoke":
            weights = contract["weights"]
            weighted = math.exp(math.fsum(weights[shape] * math.log(speedup)
                                          for shape, speedup in shape_scores.items()))
            if not _agrees(score, weighted):
                raise ValueError("Uniform evaluator score does not match the frozen task weights")


def native_result(raw, mode=None):
    """Summarize feedback while preserving UUIDs, verdicts, and frozen scores."""
    mode = raw["mode"] if mode is None else mode
    if mode == "profile":
        return {"status": "ok" if raw["all_pass"] else "incorrect", "passed": raw["all_pass"],
                "profiler": "ncu", "shape_id": next(iter(raw["shapes"])),
                "workload_uuid": raw.get("profile_workload_uuid"), "kernels": raw.get("profile_kernels", [])}
    workloads, latencies, speedups, failures = {}, {}, {}, []
    max_abs_error = None
    for shape, row in raw["shapes"].items():
        if row["all_pass"] and mode == "evaluate":
            latencies[shape] = row["candidate"]["median_us"]
            speedups[shape] = row["speedup"]
        for uuid, case in row["workloads"].items():
            feedback = {"shape": shape, "status": case["status"], "all_pass": case["all_pass"],
                        "seeds": {str(check["seed"]): check["all_pass"] for check in case["checks"]}}
            if "candidate" in case:
                feedback.update(candidate_us=case["candidate"]["median_us"],
                                reference_us=case["reference"]["median_us"], speedup=case["speedup"])
            if not case["all_pass"]:
                feedback["checks"] = case["checks"]
                for key in ("failure_stage", "error_summary"):
                    if key in case:
                        feedback[key] = case[key]
                failures.append(f"{shape}/{uuid}: {case['status']}")
            for check in case["checks"]:
                for output in check.get("outputs", []):
                    error = output.get("max_abs_error")
                    if type(error) in {int, float} and math.isfinite(error):
                        max_abs_error = error if max_abs_error is None else max(max_abs_error, error)
            workloads[uuid] = feedback
    result = {"all_pass": raw["all_pass"], "mode": "full" if mode == "evaluate" else "correctness_only",
              "n_shapes": len(raw["shapes"]), "correctness_total": len(workloads), "max_abs_err": max_abs_error,
              "correctness_passed": sum(row["all_pass"] for row in workloads.values()),
              "latency_us_by_shape": latencies, "speedup_by_shape": speedups, "failures": failures,
              "workload_feedback": workloads}
    if mode == "check":
        result.update(passed=raw["all_pass"], shape_id=next(iter(raw["shapes"])))
    if raw["all_pass"] and mode == "evaluate":
        result.update(latency_us_geomean=_geomean(latencies.values()), performance_score=raw["speedup"],
                      performance_objective="frozen_reference_geomean_speedup",
                      speedup_vs_ref_geomean=raw["speedup"], min_shape_speedup=raw["min_shape_speedup"])
    return result


def run_evaluation(task, candidate, output, *, mode="evaluate", phase="search", shape=None, workload=None,
                   queue_state=None, cancelled=None, timeout=7200, profile_report=None):
    """Run frozen CPU prep, then measure with the canonical flock held until teardown."""
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        raise RuntimeError("The trusted evaluator requires HISTORICAL_WSL")
    if not _positive(timeout):
        raise ValueError("Evaluator needs a positive active-time limit")
    candidate = _candidate(candidate)
    output = Path(output).absolute()
    directory = output.parent
    if (directory.is_symlink() or not directory.resolve().is_relative_to(WSL_PROJECT.resolve())
            or not candidate.parent.resolve().is_relative_to(WSL_PROJECT.resolve())):
        raise ValueError("Candidate and evaluator evidence belong in the private WSL project")
    invocation, contract = plan(task, candidate, output, mode=mode, phase=phase, shape=shape,
                                workload=workload, profile_report=profile_report)
    run = directory.parent.parent
    if phase != "smoke" and run.is_relative_to(WSL_PROJECT / "runs"):
        frozen = _json(run / "run.json")["evaluator_runtime"]["files_sha256"]
        if frozen != invocation["evaluator_runtime_sha256"]:
            raise ValueError("Trusted evaluator runtime changed after this run started")
    directory.mkdir(parents=True, exist_ok=True)
    evidence = [output, *(directory / name for name in
                ("invocation.json", "adapter.json", "evaluation.log", "gpu-ready", "gpu-permit", "private-tmp"))]
    if mode == "profile":
        evidence.extend((Path(invocation["profile_report"]), directory / "profile.csv"))
    if any(path.exists() or path.is_symlink() for path in evidence):
        raise FileExistsError("Use a fresh evaluator record directory")
    invocation.update(timeout_active_seconds=timeout, candidate_entry_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
    _save(directory / "invocation.json", invocation)
    record = {"queue_seconds": 0.0, "gpu_seconds": 0.0, "status": "failed"}
    started = time.monotonic()
    process = importer = acquired_at = None
    try:
        env = _environment(directory)
        # Open the existing lock file without altering its content or replacing its inode.
        descriptor = os.open(GPU_LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise ValueError("The existing GPU lock must be a regular file")
            lock_identity = os.fstat(descriptor)
            record["gpu_lock_inode"] = lock_identity.st_ino
            record["gpu_lock_device"] = lock_identity.st_dev
            ready, permit = directory / "gpu-ready", directory / "gpu-permit"
            with (directory / "evaluation.log").open("xb") as log:
                deadline = started + timeout
                process = _spawn(invocation["argv"], log=log, env=env, lock_fd=descriptor, cwd=directory)
                state = _await(process, cancelled, deadline, ready=ready)
                if state is not None:
                    raise RuntimeError(f"Frozen evaluator exited during CPU preflight (exit {state})")
                acquired_at = _acquire(descriptor, process, record, cancelled, queue_state)
                deadline += record["queue_seconds"]
                _check_stop(cancelled, deadline)
                with permit.open("xb"):
                    pass
                code = _await(process, cancelled, deadline)
                if code != 0:
                    raise RuntimeError(f"Frozen evaluator exited with code {code}")
                if not _regular(output) or output.stat().st_size > 32 * 1024**2:
                    raise RuntimeError("Frozen evaluator result is invalid or too large")
                raw = _json(output)
                validate_result(raw, invocation, contract)
                if mode == "profile" and raw["all_pass"]:
                    report = Path(invocation["profile_report"])
                    if not _regular(report) or report.stat().st_size == 0:
                        raise RuntimeError("NCU returned no report artifact")
                    csv_path = directory / "profile.csv"
                    with csv_path.open("xb") as stream:
                        importer = _spawn(invocation["import_argv"], log=log, env=env, lock_fd=descriptor,
                                          cwd=directory, stdout=stream)
                        code = _await(importer, cancelled, deadline)
                    if code != 0:
                        raise RuntimeError(f"NCU report import exited with code {code}")
                    raw["profile_kernels"] = _profile_metrics(csv_path)
                    record["profile_report"] = report.name
                    record["profile_csv"] = csv_path.name
            record["status"] = "passed" if raw["all_pass"] else "incorrect"
            record["feedback"] = native_result(raw)
            return raw
        finally:
            try:
                _stop_group(importer)
                _stop_group(process)
                if acquired_at is not None:
                    record["gpu_seconds"] = time.monotonic() - acquired_at
            finally:
                os.close(descriptor)
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, EvaluationStopped)):
            record["status"] = "stopped"
        record["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["wall_seconds"] = time.monotonic() - started
        record["active_seconds"] = record["wall_seconds"] - record["queue_seconds"]
        _save(directory / "adapter.json", record)


def main():
    parser = argparse.ArgumentParser(description="Plan or execute a fixed-fixture evaluator smoke.")
    parser.add_argument("task", choices=SMOKE_CASES)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("evaluate", "profile"), default="evaluate")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    shape, uuid = SMOKE_CASES[args.task]
    options = {"phase": "smoke", "mode": args.mode, "shape": shape,
               "workload": uuid if args.mode == "evaluate" else None}
    if not args.execute:
        invocation, _ = plan(args.task, args.candidate, args.output, **options)
        print(json.dumps(invocation, indent=2))
        return
    previous = signal.getsignal(signal.SIGTERM)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    try:
        raw = run_evaluation(args.task, args.candidate, args.output, timeout=args.timeout,
                             cancelled=lambda: stopped, **options)
        print(json.dumps(native_result(raw), indent=2, allow_nan=False))
        if raw["all_pass"] is not True:
            raise SystemExit(1)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
