"""Run the full JustGoal DSA and MoE protocol with bounded immutable input storage."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory
import time

import torch

from justgoal_compact_cache import CompactInputCache
from justgoal_evaluator import (
    DEPENDENCIES, QUALIFICATION_ROOT, TIMING_SAMPLES, check_outputs, collect_profile,
    geo_mean, load_selection, shape_result, telemetry,
)
from justgoal_evaluator_cached import PlannedInputs, _device_identity
from justgoal_evaluator_prepared import _assigned_cases, _check_gpu_paths, _measure, _wait_for_gpu
from justgoal_worker import WorkloadCandidateError
from justgoal_worker_compact import CompactWorkloadWorker


@contextmanager
def _scratch_directory(root):
    if os.name != "posix":
        with TemporaryDirectory(prefix=".strict-eval-", dir=root) as directory:
            yield Path(directory)
        return

    import fcntl

    # Publish the directory only once its lease is locked. The next GPU lock
    # holder can reclaim it if a time-budget cancellation kills this process.
    with TemporaryDirectory(prefix=".strict-start-", dir=root) as directory:
        draft = Path(directory)
        scratch = draft.with_name(".strict-eval-" + draft.name.removeprefix(".strict-start-"))
        with (draft / ".lease").open("xb") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            draft.rename(scratch)
            try:
                yield scratch
            finally:
                shutil.rmtree(scratch)


def _reap_scratch(current):
    if os.name != "posix":
        return

    import fcntl

    for scratch in current.parent.glob(".strict-eval-*"):
        if scratch == current or scratch.is_symlink():
            continue
        try:
            fd = os.open(scratch / ".lease", os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        with os.fdopen(fd, "rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            shutil.rmtree(scratch)


class StrictInputs(PlannedInputs):
    def __init__(self, cache, cases, seeds, mode, members, *, public_timing_cache=None):
        self.public_timing_cache = public_timing_cache
        super().__init__(cache, cases, seeds, mode, members)
        self.counts["scratch_cases"] = 0

    def _find(self, key):
        uuid, seed = key
        if self.public_timing_cache is not None and seed == 0 and not self.options[key]:
            case = self.public_timing_cache.find(self.members[uuid], 0, with_oracle=False)
            if case is not None:
                return case
        return super()._find(key)

    def get(self, uuid, seed):
        first_use = (uuid, seed) not in self.resolved
        entry = super().get(uuid, seed)
        if first_use and entry.scratch:
            self.counts["scratch_cases"] += 1
        return entry

    def release(self, uuid):
        self.cache.clear_workload(uuid)
        for key in self.options:
            entry = self.prepared[key]
            if key[0] == uuid and entry is not None and entry.scratch:
                self.prepared[key] = None
                self.resolved.discard(key)


def _evaluate_workload(task, uuid, seeds, worker, inputs, outputs, frozen_us, mode, stages):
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
            verdict = check_outputs(actual, expected, outputs, task)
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


def _run_selection(args, selection, cases, seeds, inputs, frozen, stages, worker_class):
    output_names = list(selection.definition["outputs"])
    profile_uuid = next(iter(cases.values()))[0] if args.mode == "profile" else None
    rows = {}
    worker_started = time.monotonic()
    with worker_class(args.candidate) as worker:
        stages["worker_startup"] = time.monotonic() - worker_started
        for shape, uuids in cases.items():
            workloads = {}
            for uuid in uuids:
                try:
                    workloads[uuid] = _evaluate_workload(
                        args.task, uuid, seeds, worker, inputs, output_names, frozen[uuid], args.mode, stages,
                    )
                finally:
                    if uuid != profile_uuid:
                        with _measure(stages, "cache_scratch_cleanup"):
                            inputs.release(uuid)
            rows[shape] = shape_result(shape, workloads, seeds, args.mode)
        worker_closing = time.monotonic()
    stages["worker_shutdown"] = time.monotonic() - worker_closing
    stages.update(worker.stage_seconds)
    all_pass = all(row["all_pass"] for row in rows.values())
    out = {"task": args.task, "mode": args.mode, "shapes": rows, "all_pass": all_pass,
           "aggregation": "equal-weight geometric mean within each shape, then across shapes",
           "candidate_execution": "isolated_workload_worker",
           "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
           "candidate_worker_peak_allocated_mib": worker.peak_allocated_mib}
    if args.mode == "evaluate":
        out["candidate_timing_source"] = "worker_cuda_events"
        if all_pass:
            out["speedup"] = geo_mean(row["speedup"] for row in rows.values())
            out["min_shape_speedup"] = min(row["speedup"] for row in rows.values())
    return out, profile_uuid


def _evaluate(args, selection, cases, seeds, inputs, frozen, scratch, stages):
    with _measure(stages, "gpu_permit_wait"):
        _wait_for_gpu(args.gpu_ready, args.gpu_permit)
    with _measure(stages, "cache_scratch_cleanup"):
        _reap_scratch(scratch)
    _disable_tf32()
    started = time.monotonic()
    with _measure(stages, "gpu_telemetry"):
        before = telemetry()
    worker_class = partial(CompactWorkloadWorker, staging_root=scratch)
    out, profile_uuid = _run_selection(args, selection, cases, seeds, inputs, frozen, stages, worker_class)
    try:
        if profile_uuid and out["all_pass"]:
            out["profile_workload_uuid"] = profile_uuid
            with _measure(stages, "cache_access"):
                profile_input = inputs.get(profile_uuid, 0)
            with _measure(stages, "ncu_capture"):
                collect_profile(worker_class, args, profile_input)
    finally:
        if profile_uuid:
            with _measure(stages, "cache_scratch_cleanup"):
                inputs.release(profile_uuid)
        out["elapsed_s"] = time.monotonic() - started
        with _measure(stages, "gpu_telemetry"):
            after = telemetry()
        out["gpu_telemetry"] = {
            "columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
            "before": before, "after": after,
        }
        out["input_cache"] = {"identity": inputs.cache.identity, "phase": args.cache_phase, **inputs.counts}
        out["stage_seconds"] = dict(stages)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(out, stream, indent=2, allow_nan=False)
            stream.write("\n")


def _disable_tf32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _warm_cache(lock_path, cases, seeds, inputs, scratch):
    import fcntl

    with lock_path.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _reap_scratch(scratch)
        _disable_tf32()
        for uuids in cases.values():
            for uuid in uuids:
                try:
                    for seed in dict.fromkeys([*seeds, 0]):
                        inputs.get(uuid, seed)
                finally:
                    inputs.release(uuid)
    print(json.dumps({"cache": inputs.counts, "cache_identity": inputs.cache.identity}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("dsa_decode_fwd", "moe_fp8_fwd"), required=True)
    parser.add_argument("--mode", choices=("evaluate", "profile", "check", "warm-cache"), required=True)
    parser.add_argument("--candidate", type=Path)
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
    parser.add_argument("--max-cache-gib", type=int, required=True)
    parser.add_argument("--global-gpu-lock", type=Path)
    args = parser.parse_args(argv)
    _check_gpu_paths(parser, args)
    warm = args.mode == "warm-cache"
    if not args.cache_root.is_absolute() or args.max_cache_gib < 1:
        parser.error("Provide an absolute trusted cache root and a positive input budget in GiB")
    if args.cache_phase == "final" and args.mode not in {"evaluate", "warm-cache"}:
        parser.error("Profile and check use only the search cache")
    if warm:
        if (args.gpu_ready or not args.global_gpu_lock or not args.global_gpu_lock.is_absolute()
                or args.global_gpu_lock.resolve() != (DEPENDENCIES.parent / "gpu.lock").resolve()):
            parser.error("Warm-up requires the existing shared JustGoal GPU lock")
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
    args.cache_root.mkdir(parents=True, exist_ok=True)
    with _scratch_directory(args.cache_root) as scratch:
        with _measure(stages, "cache_index"):
            create_cache = partial(
                CompactInputCache, args.cache_root, selection, args.qualification_root,
                scratch_root=scratch, max_bytes=args.max_cache_gib * 2**30,
                identity={"gpu": _device_identity()},
            )
            cache = create_cache(phase=args.cache_phase)
            # Final scoring measures a fresh kernel run on the same public seed-0
            # input. Held-out correctness seeds and oracle outputs stay private.
            public = create_cache(phase="search") if args.cache_phase == "final" else None
            inputs = StrictInputs(cache, cases, seeds, args.mode, members, public_timing_cache=public)
        try:
            if warm:
                _warm_cache(args.global_gpu_lock, cases, seeds, inputs, scratch)
            else:
                _evaluate(args, selection, cases, seeds, inputs, frozen, scratch, stages)
        finally:
            cache.close()


if __name__ == "__main__":
    main()
