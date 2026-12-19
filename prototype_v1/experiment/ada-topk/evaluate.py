"""Evaluate hard_topk_ada_fp32 using Prototype's isolated candidate worker."""

import argparse
import json
import math
import shutil
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from task import PERFORMANCE_SEED, SAMPLES, SHAPES

BATCH = Path(__file__).resolve().parent
STUDY = BATCH.parents[2] / "experiments/shape-harness-vs-serial"
sys.path.insert(0, str(STUDY))
from candidate_worker import CandidateWorker, CandidateWorkerError
from isolated_evaluator import collect_profile, telemetry


def generated(shape, seed, variant):
    b, n, k = SHAPES[shape]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((b, n), generator=generator, dtype=torch.float32)
    if variant == "negative":
        x = -x.abs() - 1
    elif variant == "extreme_finite":
        x = torch.sigmoid(x).mul(1e37).sub(2e38)
    elif variant == "subnormal":
        bits = torch.zeros((b, n), dtype=torch.int32)
        bits[:, :k] = -2147483647  # Negative minimum subnormal.
        bits[:, k] = -2147483648  # Negative zero.
        bits[:, -k:] = torch.arange(1, k + 1, dtype=torch.int32)
        x = bits.view(torch.float32)
    elif variant == "cutoff_ties":
        x = -x.abs().mul(4).floor() - 4
        for row in x:
            columns = torch.randperm(n, generator=generator)[:k + 3]
            row[columns] = 3
            if k > 1:
                row[columns[0]] = 9
    return x


def check_outputs(x, k, outputs):
    b, n = x.shape
    if len(outputs) != 2:
        return "Expected two output tensors"
    values, indices = outputs
    if (values is None or indices is None or values.shape != (b, k) or indices.shape != (b, k)
            or values.dtype != torch.float32 or indices.dtype != torch.int64):
        return "output shape/dtype/device mismatch"
    values, indices = values.cpu(), indices.cpu()
    if not bool(((0 <= indices) & (indices < n)).all()):
        return "index out of range"
    ordered = indices.sort(dim=1).values
    if not bool((ordered[:, 1:] > ordered[:, :-1]).all()):
        return "repeated index"
    if not torch.equal(values, x.gather(1, indices)):
        return "values differ from gather"
    if not torch.equal(values, torch.topk(x, k, dim=1, sorted=True).values):
        return "values differ from exact sorted top-k"
    return None


def check_seed(worker, shape, seed):
    k = SHAPES[shape][2]
    failures = {}
    input_verdicts = []
    for variant in ("normal", "negative", "extreme_finite", "subnormal", "cutoff_ties", "same_storage"):
        x = generated(shape, seed, "normal" if variant == "same_storage" else variant)
        inputs = {"x": x, "k": k}
        replacement = None
        if variant == "same_storage":
            replacement = generated(shape, seed, "cutoff_ties")
            inputs["replay_x"] = replacement
        try:
            outputs, unchanged = worker.check(inputs)
            input_verdicts.append(unchanged)
            if not unchanged:
                error = "input changed"
            elif replacement is None:
                error = check_outputs(x, k, outputs)
            elif any(t is None or t.shape != (2, x.shape[0], k) for t in outputs):
                error = "output shape/dtype/device mismatch"
            else:
                error = check_outputs(x, k, [t[0] for t in outputs]) or check_outputs(
                    replacement, k, [t[1] for t in outputs])
        except CandidateWorkerError as failure:
            error = str(failure)
            input_verdicts.append(False if "changed the input" in error else None)
        if error:
            failures[variant] = error
    check = {"seed": seed, "all_pass": not failures, "failures": failures}
    if None not in input_verdicts or False in input_verdicts:
        check["inputs_unchanged"] = all(input_verdicts)
    for reason in ("Expected two output tensors", "output shape/dtype/device mismatch"):
        if reason in failures.values():
            check["reason"] = reason
            break
    return check


def evaluate_shape(worker, shape, seeds, mode):
    checks = [check_seed(worker, shape, seed) for seed in seeds]
    row = {"checks": checks, "all_pass": all(check["all_pass"] for check in checks)}
    if row["all_pass"] and mode == "evaluate":
        inputs = {"x": generated(shape, PERFORMANCE_SEED, "normal"), "k": SHAPES[shape][2]}
        outputs, unchanged = worker.check(inputs)
        error = check_outputs(inputs["x"], inputs["k"], outputs)
        if error or not unchanged:
            row.update(all_pass=False, timing_input_error=error or "input changed")
        else:
            values = worker.timing(inputs, count=SAMPLES)
            row["candidate"] = {"median_us": statistics.median(values), "samples_us": values}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("evaluate", "check", "profile"), required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-deps", type=Path, required=True)
    parser.add_argument("--ncu", type=Path)
    parser.add_argument("--ncu-launch-cap", type=int)
    parser.add_argument("--ncu-report", type=Path)
    args = parser.parse_args()
    shapes = args.shapes.split(",")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if set(shapes) - SHAPES.keys() or len(shapes) != len(set(shapes)):
        parser.error("Invalid Shapes")
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        parser.error("Invalid seeds")
    if args.mode in ("profile", "check") and len(shapes) != 1:
        parser.error("Select one Shape for a diagnostic")
    if args.mode == "profile" and not (args.ncu and args.ncu.is_absolute()
                                      and args.ncu_launch_cap and args.ncu_launch_cap > 0 and args.ncu_report):
        parser.error("Profile requires a collector, launch cap and report path")
    sys.path.insert(0, str(args.worker_deps.resolve(strict=True)))
    # CommandEvaluator already holds the global GPU lock for this process tree.
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (8, 9) or "RTX 4060 Laptop GPU" not in device.name:
        raise RuntimeError(f"Expected the RTX 4060 Laptop GPU, got {device.name}")
    torch.set_num_threads(2)
    before = telemetry()
    start = time.monotonic()
    with TemporaryDirectory(prefix="prototype-topk-eval-") as directory:
        source = Path(directory) / "source"
        shutil.copytree(args.candidate.parent, source)
        entry = source / "_prototype_topk_entry.py"
        with entry.open("xb") as stream:
            stream.write((BATCH / "worker_entry.py").read_bytes())
        with CandidateWorker(entry) as worker:
            rows = {shape: evaluate_shape(worker, shape, seeds, args.mode) for shape in shapes}
        passed = all(row["all_pass"] for row in rows.values())
        if args.mode == "profile" and passed:
            shape = shapes[0]
            args.candidate = entry
            collect_profile(CandidateWorker, args, {"x": generated(shape, seeds[0], "normal"), "k": SHAPES[shape][2]})
    out = {"task": "hard_topk_ada_fp32", "mode": args.mode, "shapes": rows, "all_pass": passed,
           "torch": torch.__version__, "cuda": torch.version.cuda, "device": device.name,
           "vram_mib": device.total_memory / 2**20, "elapsed_s": time.monotonic() - start,
           "candidate_worker_peak_allocated_mib": worker.peak_allocated_mib,
           "gpu_telemetry": {"columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
                             "before": before, "after": telemetry()}}
    if passed and args.mode == "evaluate":
        out["geomean_us"] = math.exp(statistics.mean(math.log(row["candidate"]["median_us"]) for row in rows.values()))
    if args.mode == "profile":
        out["profile_seed"] = seeds[0]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(out, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
