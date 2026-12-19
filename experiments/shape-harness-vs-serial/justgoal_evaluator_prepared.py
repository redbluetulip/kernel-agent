"""Run JustGoal scoring and diagnostic checks with preparation outside the GPU lock."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

from justgoal_evaluator import (
    DEPENDENCIES, QUALIFICATION_ROOT, TASK_IDS, TIMING_SAMPLES, Oracle, check_outputs,
    collect_profile, geo_mean, load_inputs, load_selection, oracle_cache_path, reference_for,
    shape_result, telemetry,
)
from justgoal_worker import WorkloadCandidateError
from justgoal_worker_prepared import PreparedWorkloadWorker
from justgoal_workloads import _sha256


@contextmanager
def _measure(stages, phase):
    started = time.monotonic()
    try:
        yield
    finally:
        stages[phase] += time.monotonic() - started


def _evaluate_workload(selection, row, seeds, worker, oracle, frozen_us, mode, stages):
    """Keep the original seed ordering and compare before timing the saved input."""
    result = {"all_pass": False, "checks": []}
    output_names = list(selection.definition["outputs"])
    try:
        for seed in seeds:
            with _measure(stages, "input_preparation"):
                inputs = load_inputs(selection, row, seed)
            oracle_seed = 0 if selection.task_id == "gdn_fwd" and seed == 101 else seed
            with _measure(stages, "oracle"):
                expected = oracle.expected(row["uuid"], oracle_seed, inputs)
            try:
                actual, unchanged = worker.check(inputs, retain_for_timing=mode == "evaluate" and seed == 0)
            except WorkloadCandidateError as error:
                result["status"] = error.kind
                result["checks"].append({"seed": seed, "all_pass": False, "reason": error.kind})
                return result
            with _measure(stages, "comparison"):
                verdict = check_outputs(actual, expected, output_names, selection.task_id)
            verdict.update(seed=seed, inputs_unchanged=unchanged is True)
            verdict["all_pass"] &= verdict["inputs_unchanged"]
            result["checks"].append(verdict)
            del inputs, expected, actual
            if not verdict["all_pass"]:
                result["status"] = "incorrect"
                return result

        if mode == "evaluate":
            if 0 in seeds:
                inputs = None  # Replay the privately retained seed-0 staging file.
            else:
                with _measure(stages, "input_preparation"):
                    inputs = load_inputs(selection, row, 0)
            try:
                samples = worker.timing(inputs, count=TIMING_SAMPLES)
            except WorkloadCandidateError as error:
                result["status"] = error.kind
                return result
            latency = statistics.median(samples)
            result.update(reference={"median_us": frozen_us, "source": "frozen_qualification"},
                          candidate={"median_us": latency, "samples_us": samples,
                                     "method": "CUDA events; 64 MiB eviction before each sample"},
                          speedup=frozen_us / latency)
        result.update(status="pass", all_pass=True)
        return result
    finally:
        worker.discard_timing_input()


def _check_gpu_paths(parser, args):
    if args.gpu_ready is None and args.gpu_permit is None:
        return
    if (args.gpu_ready is None or args.gpu_permit is None
            or not args.gpu_ready.is_absolute() or not args.gpu_permit.is_absolute()
            or args.gpu_ready == args.gpu_permit
            or any(p.exists() or p.is_symlink() for p in (args.gpu_ready, args.gpu_permit))):
        parser.error("GPU coordination requires two distinct, fresh absolute marker paths")


def _wait_for_gpu(ready, permit):
    """Signal completion of CPU-only preparation and await the lock owner."""
    with ready.open("xb"):
        pass
    while not permit.is_file():
        time.sleep(0.02)


def _assigned_cases(parser, args, selection):
    shapes = args.shapes.split(",")
    try:
        seeds = [int(seed) for seed in args.seeds.split(",")]
    except ValueError:
        parser.error("Expected distinct nonnegative seeds")
    if len(shapes) != len(set(shapes)) or not set(shapes) <= set(selection.shape_ids):
        parser.error("Invalid shape set")
    if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
        parser.error("Expected distinct nonnegative seeds")
    if args.mode == "profile" and (len(shapes) != 1 or not args.ncu or not args.ncu.is_absolute()
                                   or not args.ncu_report or not args.ncu_launch_cap or args.ncu_launch_cap < 1):
        parser.error("Profile requires one shape, an absolute NCU executable, an artifact path and a launch cap")
    if args.mode == "check" and (len(shapes) != 1 or seeds != [0]
                                 or any(p is not None for p in (args.ncu, args.ncu_report, args.ncu_launch_cap))):
        parser.error("Check requires one shape and seed 0, without profiling options")
    cases = {shape: selection.groups[shape]["workload_uuids"] for shape in shapes}
    if args.workload is not None:
        if args.mode != "check" or args.workload not in cases[shapes[0]]:
            parser.error("Workload must belong to the shape selected for check")
        cases[shapes[0]] = [args.workload]
    return cases, seeds


def _verify_check_inputs(selection, cases):
    # A diagnostic reads only the requested captures. Its asset hashing should scale with that scope.
    members = selection.by_uuid
    keys = {item["path"].removeprefix("./")
            for uuids in cases.values() for uuid in uuids
            for item in members[uuid]["inputs"].values() if item["type"] == "safetensors"}
    for key in sorted(keys):
        path = selection.assets[key]
        if _sha256(path) != selection.provenance["captured_tensors"][key]["sha256"]:
            raise ValueError(f"Captured JustGoal tensor file changed: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_IDS, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mode", choices=("evaluate", "profile", "check"), required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--workload")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--qualification-root", type=Path, default=QUALIFICATION_ROOT)
    parser.add_argument("--ncu", type=Path)
    parser.add_argument("--ncu-launch-cap", type=int)
    parser.add_argument("--ncu-report", type=Path)
    parser.add_argument("--gpu-ready", type=Path)
    parser.add_argument("--gpu-permit", type=Path)
    args = parser.parse_args()
    _check_gpu_paths(parser, args)

    sys.path.insert(0, str(DEPENDENCIES))
    stages = defaultdict(float)
    with _measure(stages, "asset_preflight"):
        selection = load_selection(args.task, qualification_root=args.qualification_root,
                                   verify_assets=args.mode != "check")
        cases, seeds = _assigned_cases(parser, args, selection)
        if args.mode == "check":
            _verify_check_inputs(selection, cases)
        frozen = json.loads(args.reference_file.read_text(encoding="utf-8"))[args.task]
        if set(frozen) != set(selection.by_uuid) or any(type(t) not in (int, float)
                                                       or not math.isfinite(t) or t <= 0 for t in frozen.values()):
            parser.error("Frozen reference must contain exactly one positive latency per workload")
    with _measure(stages, "oracle_setup"):
        result_root = args.output.resolve().parent
        cache = (result_root.parent.parent / ".oracle-cache" if result_root.parent.name == "checks"
                 else oracle_cache_path(args.output))
        oracle = Oracle(selection, reference_for(selection, args.qualification_root), cache,
                        args.qualification_root)

    if args.gpu_ready is not None:
        with _measure(stages, "gpu_permit_wait"):
            _wait_for_gpu(args.gpu_ready, args.gpu_permit)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    started = time.monotonic()
    with _measure(stages, "gpu_telemetry"):
        before = telemetry()
    rows = {}
    members = selection.by_uuid
    worker_started = time.monotonic()
    with PreparedWorkloadWorker(args.candidate) as worker:
        stages["worker_startup"] = time.monotonic() - worker_started
        for shape, uuids in cases.items():
            workloads = {
                uuid: _evaluate_workload(selection, members[uuid], seeds, worker, oracle, frozen[uuid], args.mode, stages)
                for uuid in uuids
            }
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
    try:
        if all_pass and args.mode == "profile":
            uuid = next(iter(cases.values()))[0]
            out["profile_workload_uuid"] = uuid
            with _measure(stages, "input_preparation"):
                inputs = load_inputs(selection, members[uuid], 0)
            with _measure(stages, "ncu_capture"):
                collect_profile(PreparedWorkloadWorker, args, inputs)
    finally:
        out["elapsed_s"] = time.monotonic() - started
        with _measure(stages, "gpu_telemetry"):
            after = telemetry()
        out["gpu_telemetry"] = {
            "columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
            "before": before, "after": after,
        }
        out["stage_seconds"] = dict(stages)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
