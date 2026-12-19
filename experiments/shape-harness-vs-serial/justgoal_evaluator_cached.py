"""Evaluate GDN with shared, trusted input and oracle artifacts."""

import argparse
from collections import defaultdict
from functools import partial
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

from justgoal_evaluator import (
    DEPENDENCIES, QUALIFICATION_ROOT, TIMING_SAMPLES, check_outputs, collect_profile,
    geo_mean, load_selection, shape_result, telemetry,
)
from justgoal_evaluator_prepared import _assigned_cases, _check_gpu_paths, _measure, _wait_for_gpu
from justgoal_input_cache import InputCache
from justgoal_worker import WorkloadCandidateError
from justgoal_worker_cached import CachedWorkloadWorker


def _device_identity():
    # This queries the driver without starting any CUDA work. The UUID prevents
    # a hardware replacement or driver change from silently reusing old oracles.
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
        text=True, stderr=subprocess.STDOUT, timeout=5,
    )
    if not output.strip():
        raise RuntimeError("Could not identify the GPU for the input cache")
    return output.splitlines()


class PlannedInputs:
    """Read the small cache receipts before entering the GPU queue."""

    def __init__(self, cache, cases, seeds, mode, members):
        self.cache = cache
        self.members = members
        self.options = {(uuid, seed): True for uuids in cases.values() for uuid in uuids for seed in seeds}
        if mode in {"evaluate", "warm-cache"}:
            for uuids in cases.values():
                for uuid in uuids:
                    self.options.setdefault((uuid, 0), False)
        elif mode == "profile":
            self.options.setdefault((next(iter(cases.values()))[0], 0), False)
        self.prepared = {key: self._find(key) for key in self.options}
        self.counts = {"requests": len(self.options), "preflight_hits": sum(
            entry is not None for entry in self.prepared.values()
        ), "first_use_hits": 0, "built": 0}
        self.resolved = set()

    def _find(self, key):
        uuid, seed = key
        return self.cache.find(self.members[uuid], seed, with_oracle=self.options[key])

    def get(self, uuid, seed):
        key = (uuid, seed)
        case = self.prepared[key]
        if key in self.resolved:
            return case
        if case is None:
            case = self._find(key)  # A different session may have populated it while we queued.
        if case is None:
            case = self.cache.build(self.members[uuid], seed, with_oracle=self.options[key])
            self.counts["built"] += 1
        else:
            self.counts["first_use_hits"] += 1
        self.prepared[key] = case
        self.resolved.add(key)
        return case


def _evaluate_case(uuid, seeds, worker, inputs, outputs, frozen_us, mode, stages):
    result = {"all_pass": False, "checks": []}
    for seed in seeds:
        with _measure(stages, "cache_access"):
            case = inputs.get(uuid, seed)
        with _measure(stages, "oracle_read"):
            expected = inputs.cache.load_expected(case)
        try:
            actual, unchanged = worker.check(case)
        except WorkloadCandidateError as error:
            result["status"] = error.kind
            result["checks"].append({"seed": seed, "all_pass": False, "reason": error.kind})
            return result
        with _measure(stages, "comparison"):
            verdict = check_outputs(actual, expected, outputs, "gdn_fwd")
        verdict.update(seed=seed, inputs_unchanged=unchanged is True)
        verdict["all_pass"] &= verdict["inputs_unchanged"]
        for output in verdict.get("outputs", ()):
            error = output.get("max_abs_error")
            if isinstance(error, float) and not math.isfinite(error):
                output["max_abs_error"] = None
                output["nonfinite_max_abs_error"] = json.dumps(error)
        result["checks"].append(verdict)
        del expected, actual
        if not verdict["all_pass"]:
            result["status"] = "incorrect"
            return result
    if mode == "evaluate":
        with _measure(stages, "cache_access"):
            timing_input = inputs.get(uuid, 0)
        try:
            samples = worker.timing(timing_input, count=TIMING_SAMPLES)
        except WorkloadCandidateError as error:
            result["status"] = error.kind
            return result
        latency = statistics.median(samples)
        result.update(
            reference={"median_us": frozen_us, "source": "frozen_qualification"},
            candidate={"median_us": latency, "samples_us": samples,
                       "method": "CUDA events; 64 MiB eviction before each sample"},
            speedup=frozen_us / latency,
        )
    result.update(status="pass", all_pass=True)
    return result


def _evaluate_selection(cases, seeds, worker, inputs, outputs, frozen, mode, stages, *, fail_fast):
    rows = {}
    for shape, uuids in cases.items():
        workloads = {}
        for uuid in uuids:
            verdict = _evaluate_case(uuid, seeds, worker, inputs, outputs, frozen[uuid], mode, stages)
            workloads[uuid] = verdict
            if fail_fast and not verdict["all_pass"]:
                rows[shape] = shape_result(shape, workloads, seeds, mode)
                return rows, {"shape": shape, "workload_uuid": uuid, "status": verdict["status"]}
        rows[shape] = shape_result(shape, workloads, seeds, mode)
    return rows, None


def _warm_cache(lock_path, inputs):
    import fcntl

    # Require the existing experiment lock and never replace its inode.
    with lock_path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for uuid, seed in inputs.options:
            inputs.get(uuid, seed)
    print(json.dumps({"cache": inputs.counts, "cache_identity": inputs.cache.identity}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("gdn_fwd",), required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--mode", choices=("evaluate", "profile", "check", "warm-cache"), required=True)
    parser.add_argument("--shapes")
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--workload")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--qualification-root", type=Path, default=QUALIFICATION_ROOT)
    parser.add_argument("--ncu", type=Path)
    parser.add_argument("--ncu-launch-cap", type=int)
    parser.add_argument("--ncu-report", type=Path)
    parser.add_argument("--gpu-ready", type=Path)
    parser.add_argument("--gpu-permit", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--cache-phase", choices=("search", "final"), required=True)
    parser.add_argument("--global-gpu-lock", type=Path, help="Existing flock path for trusted cache warm-up")
    parser.add_argument("--full-diagnostics", action="store_true")
    args = parser.parse_args(argv)
    _check_gpu_paths(parser, args)
    warm = args.mode == "warm-cache"
    if not args.cache_root.is_absolute():
        parser.error("Cache root must be an absolute trusted path")
    if args.cache_phase == "final" and args.mode not in {"evaluate", "warm-cache"}:
        parser.error("Diagnostic requests may only use the search cache")
    if warm:
        if args.gpu_ready or not args.global_gpu_lock or not args.global_gpu_lock.is_absolute():
            parser.error("Cache warm-up requires the existing absolute global GPU lock")
        if args.global_gpu_lock.resolve() != (DEPENDENCIES.parent / "gpu.lock").resolve():
            parser.error("Cache warm-up must use the shared JustGoal GPU lock")
    elif not (args.candidate and args.output and args.shapes and args.gpu_ready) or args.global_gpu_lock:
        parser.error("Evaluation requires candidate, output, shapes and GPU coordination markers")

    sys.path.insert(0, str(DEPENDENCIES))
    stages = defaultdict(float)
    with _measure(stages, "asset_preflight"):
        selection = load_selection(args.task, qualification_root=args.qualification_root, verify_assets=False)
        if warm and args.shapes is None:
            args.shapes = ",".join(selection.shape_ids)
        cases, seeds = _assigned_cases(parser, args, selection)
        frozen = json.loads(args.reference_file.read_text(encoding="utf-8"))[args.task]
        members = selection.by_uuid
        if set(frozen) != set(members) or any(type(t) not in (int, float)
                                              or not math.isfinite(t) or t <= 0 for t in frozen.values()):
            parser.error("Frozen reference must contain exactly one positive latency per workload")
    if args.mode == "profile" and not args.full_diagnostics:
        shape, uuids = next(iter(cases.items()))
        cases, seeds = {shape: uuids[:1]}, [0]
    with _measure(stages, "cache_index"):
        cache = InputCache(args.cache_root, selection, args.qualification_root, phase=args.cache_phase,
                           identity={"gpu": _device_identity()})
        inputs = PlannedInputs(cache, cases, seeds, args.mode, members)
    if warm:
        return _warm_cache(args.global_gpu_lock, inputs)
    with _measure(stages, "gpu_permit_wait"):
        _wait_for_gpu(args.gpu_ready, args.gpu_permit)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time.monotonic()
    with _measure(stages, "gpu_telemetry"):
        before = telemetry()
    worker_class = partial(CachedWorkloadWorker, staging_root=args.cache_root / ".worker-staging")
    worker_started = time.monotonic()
    with worker_class(args.candidate) as worker:
        stages["worker_startup"] = time.monotonic() - worker_started
        rows, stopped = _evaluate_selection(
            cases, seeds, worker, inputs, list(selection.definition["outputs"]), frozen, args.mode, stages,
            fail_fast=args.mode == "evaluate" and args.cache_phase == "search" and not args.full_diagnostics,
        )
        worker_closing = time.monotonic()
    stages["worker_shutdown"] = time.monotonic() - worker_closing
    stages.update(worker.stage_seconds)
    all_pass = all(row["all_pass"] for row in rows.values())
    out = {"task": args.task, "mode": args.mode, "shapes": rows, "all_pass": all_pass,
           "aggregation": "equal-weight geometric mean within each shape, then across shapes",
           "candidate_execution": "isolated_workload_worker",
           "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "candidate_worker_peak_allocated_mib": worker.peak_allocated_mib,
           "input_cache": {"identity": cache.identity, "phase": args.cache_phase}}
    if stopped:
        out["stopped_after_failure"] = stopped
    if args.mode == "evaluate":
        out["candidate_timing_source"] = "worker_cuda_events"
        if all_pass:
            out["speedup"] = geo_mean(row["speedup"] for row in rows.values())
            out["min_shape_speedup"] = min(row["speedup"] for row in rows.values())
    try:
        if all_pass and args.mode == "profile":
            uuid = next(iter(cases.values()))[0]
            out["profile_workload_uuid"] = uuid
            with _measure(stages, "cache_access"):
                profile_input = inputs.get(uuid, 0)
            with _measure(stages, "ncu_capture"):
                collect_profile(worker_class, args, profile_input)
    finally:
        out["elapsed_s"] = time.monotonic() - started
        with _measure(stages, "gpu_telemetry"):
            after = telemetry()
        out["gpu_telemetry"] = {
            "columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
            "before": before, "after": after,
        }
        out["input_cache"].update(inputs.counts)
        out["stage_seconds"] = dict(stages)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(out, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
