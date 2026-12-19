"""Trusted GDN evaluator. Only the isolated worker imports candidate code."""

import argparse
from pathlib import Path
import json
import math
import os
import stat
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import torch

def combine(first, second):
    samples = first["samples_us"] + second["samples_us"]
    if len(samples) != 20 or any(type(value) not in (int, float) or not math.isfinite(value)
                                 or value <= 0 for value in samples):
        raise ValueError("Invalid CUDA timing window")
    return {"median_us": statistics.median(samples), "samples_us": samples,
            "method": first["method"], "windows": "A-B-B-A"}


def evaluate_shape(task, shape, worker, seeds, mode, benchmark, select):
    checks = []
    for seed in seeds:
        inputs = benchmark.inputs(task, seed, shape)
        expected = benchmark.oracle(task, shape, seed, inputs)
        outputs, unchanged = worker.check(inputs)
        result = benchmark.check(outputs, expected)
        result.update(seed=seed, inputs_unchanged=unchanged is True)
        result["all_pass"] &= result["inputs_unchanged"]
        checks.append(result)
        del inputs, expected, outputs
        if not result["all_pass"]:
            break
    row = {"shape": shape, "checks": checks, "all_pass": all(check["all_pass"] for check in checks)}
    if not row["all_pass"]:
        return row

    if mode == "profile":
        return row

    inputs = benchmark.inputs(task, 0, shape)
    reference, row["baseline"] = select(task, shape)
    a1 = benchmark.timing(reference, inputs, 10)
    b1 = worker.timing(inputs, count=10)
    b2 = worker.timing(inputs, count=10)
    a2 = benchmark.timing(reference, inputs, 10)
    row["reference"] = combine(a1, a2)
    row["candidate"] = combine(
        {"samples_us": b1, "method": a1["method"]}, {"samples_us": b2},
    )
    row["speedup"] = row["reference"]["median_us"] / row["candidate"]["median_us"]
    return row


def read_profile_artifact(path, limit):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("Invalid isolated NCU artifact")
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("Isolated NCU artifact exceeds its size limit")
    return data


def collect_profile(worker_class, args, inputs):
    with TemporaryDirectory(prefix="shape-ncu-") as folder:
        staging = Path(folder)
        try:
            with worker_class(args.candidate, profile=(str(args.ncu), args.ncu_launch_cap, staging)) as worker:
                worker.profile(inputs)
        finally:
            try:
                log = read_profile_artifact(staging / "collector.log", 64 * 1024)
            except (OSError, ValueError):
                pass
            else:
                sys.stderr.write(log.decode("utf-8", errors="replace"))
        report = read_profile_artifact(staging / "profile.ncu-rep", 64 * 1024**2)
        with args.ncu_report.open("xb") as stream:
            stream.write(report)


def telemetry():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.STDOUT, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--task", choices=["gdn_fwd"], required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--mode", choices=["evaluate", "profile"], required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ncu", type=Path)
    parser.add_argument("--ncu-launch-cap", type=int)
    parser.add_argument("--ncu-report", type=Path)
    args = parser.parse_args()

    root = args.benchmark_root.resolve(strict=True)
    sys.path.insert(0, str(root / "deps"))
    sys.path.insert(0, str(root))
    import evaluate as benchmark
    from baselines import select
    from candidate_worker import CandidateWorker

    shapes = args.shapes.split(",")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if len(shapes) != len(set(shapes)) or not set(shapes) <= set(benchmark.shape_ids(args.task)):
        parser.error("Invalid shape set")
    if args.mode == "profile" and len(shapes) != 1:
        parser.error("Profile requires one explicit shape")
    if args.mode == "profile" and (not args.ncu or not args.ncu.is_absolute() or not args.ncu_report
                                   or args.ncu_launch_cap is None or args.ncu_launch_cap < 1):
        parser.error("Profile requires an absolute NCU binary, a positive launch cap and a report destination")

    before = telemetry()
    started = time.monotonic()
    rows = {}
    with CandidateWorker(args.candidate) as worker:
        for shape in shapes:
            rows[shape] = evaluate_shape(args.task, shape, worker, seeds, args.mode, benchmark, select)
            torch.cuda.empty_cache()

    all_pass = all(row["all_pass"] for row in rows.values())
    out = {"task": args.task, "mode": args.mode, "shapes": rows, "all_pass": all_pass,
           "aggregation": "equal-weight geometric mean of per-shape speedups; score absent unless every shape passes",
           "candidate_execution": "isolated_worker", "candidate_timing_source": "worker_cuda_events"}
    if all_pass and args.mode == "evaluate":
        speedups = [row["speedup"] for row in rows.values()]
        out["speedup"] = math.exp(statistics.mean(math.log(value) for value in speedups))
        out["min_shape_speedup"] = min(speedups)
        out["goal_reached"] = out["speedup"] >= 1.2 and out["min_shape_speedup"] >= 1.0
    out["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    out["candidate_worker_peak_allocated_mib"] = worker.peak_allocated_mib
    try:
        if args.mode == "profile" and all_pass:
            collect_profile(CandidateWorker, args, benchmark.inputs(args.task, 0, shapes[0]))
    finally:
        out["elapsed_s"] = time.monotonic() - started
        out["gpu_telemetry"] = {"columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
                                "before": before, "after": telemetry()}
        # Match the historical oracle's NaN diagnostic format. CommandEvaluator
        # normalizes nonfinite errors on failed outputs before publishing feedback.
        args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
