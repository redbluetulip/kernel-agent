"""Private Paged Decode evaluator using the frozen Prototype workload worker."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from task import ABS_TOL, REL_TOL, SHAPES, TIMING_SEED
from wall_timing import measure

BATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BATCH.parents[2] / "experiments/shape-harness-vs-serial"))
from candidate_worker import CandidateWorkerError
from isolated_evaluator import collect_profile, telemetry
from justgoal_worker import WorkloadWorker, _workload_sandbox


class PagedWorker(WorkloadWorker):
    """Use the existing immutable mmap staging with the task's full-call timer."""

    def __enter__(self):
        self.staging = TemporaryDirectory(prefix="paged-workload-")
        try:
            argv = _workload_sandbox(self.candidate, self.device, self.profiler, self.staging.name)
            boundary = argv.index("--")
            entry = argv.index("/justgoal_worker.py", boundary + 1)
            argv[entry] = "/paged_wall_timing.py"
            argv[boundary:boundary] = ["--ro-bind", str(BATCH / "wall_timing.py"), "/paged_wall_timing.py"]
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except BaseException:
            self.staging.cleanup()
            raise
        return self


def inputs_for(dimensions, seed, ragged):
    b, h, hkv, d, length, page = dimensions
    generator = torch.Generator().manual_seed(seed)
    pages = (length + page - 1) // page
    total_pages = b * pages + 8
    query = torch.randn((b, h, d), dtype=torch.bfloat16, generator=generator)
    kv = torch.randn((total_pages, page, hkv, 2 * d), dtype=torch.bfloat16, generator=generator)
    table = torch.randperm(total_pages, generator=generator)[:b*pages].reshape(b, pages).int()
    lens = torch.full((b,), length, dtype=torch.int32)
    if ragged:
        lens -= (torch.arange(b, dtype=torch.int32) * 73).remainder(length // 4)
        lens[:3] = torch.tensor([1, 15, 16] if seed % 2 else [15, 1, 17], dtype=torch.int32)
        lens[-1] = length
        # These rows both consume a complete first page so their shared page has no poisoned padding.
        table[-1, 0] = table[2, 0]
        for row, span in enumerate(lens.tolist()):
            active = (span + page - 1) // page
            if span % page:
                kv[table[row, active - 1], span % page:, :, :] = 60
            table[row, active:] = -1
    else:
        query.mul_(0.1)
        kv.mul_(0.1)
    return {"query": query, "kv_cache": kv, "block_table": table, "seq_lens": lens}


def oracle(inputs):
    query, kv_cache = inputs["query"], inputs["kv_cache"]
    _, h, d = query.shape
    _, page, hkv, _ = kv_cache.shape
    output = []
    for row, span in enumerate(inputs["seq_lens"].tolist()):
        ids = inputs["block_table"][row, :(span + page - 1) // page].long()
        kv = kv_cache[ids].reshape(-1, hkv, 2*d)[:span].float()
        k, v = kv.split(d, dim=-1)
        q = query[row].float().reshape(hkv, h // hkv, d)
        prob = (torch.einsum("hgd,lhd->hgl", q, k) / math.sqrt(d)).softmax(-1)
        output.append(torch.einsum("hgl,lhd->hgd", prob, v).reshape(h, d))
    return torch.stack(output).to(torch.bfloat16)


def check_output(outputs, unchanged, expected):
    if len(outputs) != 1:
        return {"all_pass": False, "inputs_unchanged": unchanged, "reason": "wrong output arity"}
    output = outputs[0]
    if output is None or output.shape != expected.shape or output.dtype != expected.dtype:
        return {"all_pass": False, "inputs_unchanged": unchanged, "reason": "output shape/dtype/device mismatch"}
    actual, ref = output.float(), expected.float()
    error = float((actual - ref).abs().max())
    passed = bool(torch.allclose(actual, ref, atol=ABS_TOL, rtol=REL_TOL))
    return {"all_pass": unchanged and passed, "inputs_unchanged": unchanged,
            "outputs": [{"pass": passed, "max_abs_error": error if math.isfinite(error) else None,
                         "atol": ABS_TOL, "rtol": REL_TOL}]}


def evaluate_shape(worker, shape, seeds, mode):
    dims = SHAPES[shape]
    checks = []
    for seed in seeds:
        variants = {}
        for tag, ragged in (("canonical", False), ("ragged", True)):
            inputs = inputs_for(dims, seed, ragged)
            expected = oracle(inputs)
            try:
                outputs, unchanged = worker.check(inputs)
                variants[tag] = check_output(outputs, unchanged, expected)
            except CandidateWorkerError as error:
                variants[tag] = {"all_pass": False, "detail": str(error)}
        check = {"seed": seed, "all_pass": all(row["all_pass"] for row in variants.values()), "variants": variants}
        if all("inputs_unchanged" in row for row in variants.values()):
            check["inputs_unchanged"] = all(row["inputs_unchanged"] for row in variants.values())
        if any(row.get("reason") == "output shape/dtype/device mismatch" for row in variants.values()):
            check["reason"] = "output shape/dtype/device mismatch"
        if all(row.get("outputs") for row in variants.values()):
            details = [row["outputs"][0] for row in variants.values()]
            errors = [detail["max_abs_error"] for detail in details]
            check["outputs"] = [{"pass": all(detail["pass"] for detail in details), "atol": ABS_TOL,
                                 "rtol": REL_TOL, "max_abs_error": None if None in errors else max(errors)}]
        checks.append(check)
    result = {"all_pass": all(check["all_pass"] for check in checks), "checks": checks}
    if result["all_pass"] and mode == "evaluate":
        inputs = inputs_for(dims, TIMING_SEED, False)
        expected = oracle(inputs)
        outputs, unchanged = worker.check(inputs)
        timing_check = check_output(outputs, unchanged, expected)
        result["timing_check"] = timing_check
        result["all_pass"] = timing_check["all_pass"]
        if result["all_pass"]:
            samples = worker.timing(inputs, count=20)
            result["candidate"] = {"samples_us": samples, "median_us": statistics.median(samples)}
            if hasattr(worker, "prepared_samples"):
                prepared = worker.prepared_samples
                result["expert_preplanned"] = {"samples_us": prepared, "median_us": statistics.median(prepared)}
    return result


class Expert:
    """FlashInfer is imported only by the explicitly selected host-only evaluator."""

    def __init__(self, dependencies, scratch, tensor_cores):
        for path in dependencies:
            sys.path.insert(0, str(path.resolve(strict=True)))
        os.environ["FLASHINFER_WORKSPACE_BASE"] = str(scratch)
        os.environ["CUDA_HOME"] = "/usr/local/cuda-12.6"
        os.environ["MAX_JOBS"] = "2"
        import flashinfer
        from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper

        if flashinfer.__version__ != "0.6.8":
            raise RuntimeError(f"Expected FlashInfer 0.6.8, got {flashinfer.__version__}")
        assert Path(flashinfer.__file__).resolve().is_relative_to(dependencies[0].resolve())
        scratchpad = torch.zeros(128 * 2**20, dtype=torch.uint8, device="cuda")
        options = {"use_tensor_cores": tensor_cores}
        if tensor_cores:
            options["backend"] = "fa2"
        self.wrapper = BatchDecodeWithPagedKVCacheWrapper(scratchpad, kv_layout="NHD", **options)
        self.peak_allocated_mib = 0.0

    def plan(self, query, kv_cache, block_table, seq_lens):
        _, page, kv_heads, _ = kv_cache.shape
        _, heads, d = query.shape
        counts = (seq_lens + page - 1) // page
        indptr = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
        indices = torch.cat([block_table[row, :count] for row, count in enumerate(counts.tolist())])
        last = (seq_lens - 1) % page + 1
        self.wrapper.plan(indptr, indices, last, heads, kv_heads, d, page,
                          q_data_type=query.dtype, kv_data_type=kv_cache.dtype)
        return kv_cache[..., :d], kv_cache[..., d:]

    def run(self, **inputs):
        return self.wrapper.run(inputs["query"], self.plan(**inputs))

    def update_peak(self):
        self.peak_allocated_mib = max(self.peak_allocated_mib, torch.cuda.max_memory_allocated() / 2**20)

    def check(self, inputs):
        cuda_inputs = {key: value.cuda() for key, value in inputs.items()}
        output = self.run(**cuda_inputs)
        unchanged = all(torch.equal(value, cuda_inputs[key].cpu()) for key, value in inputs.items())
        self.update_peak()
        return (output.cpu() if output.device == cuda_inputs["query"].device else None,), unchanged

    def timing(self, inputs, count):
        cuda_inputs = {key: value.cuda() for key, value in inputs.items()}
        samples = measure(self.run, cuda_inputs, count, torch)
        views = self.plan(**cuda_inputs)
        self.prepared_samples = measure(lambda query: self.wrapper.run(query, views),
                                        {"query": cuda_inputs["query"]}, count, torch)
        self.update_peak()
        return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "evaluate", "profile"), required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--worker-deps", type=Path, required=True)
    parser.add_argument("--expert", action="append", type=Path)
    parser.add_argument("--expert-scratch", type=Path)
    parser.add_argument("--tensor-cores", action="store_true")
    parser.add_argument("--ncu", type=Path)
    parser.add_argument("--ncu-launch-cap", type=int)
    parser.add_argument("--ncu-report", type=Path)
    args = parser.parse_args()
    shapes = args.shapes.split(",")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    if set(shapes) - SHAPES.keys() or len(shapes) != len(set(shapes)):
        parser.error("Invalid Shapes")
    if any(not 0 <= seed < 2**32 for seed in seeds) or len(seeds) != len(set(seeds)):
        parser.error("Invalid seeds")
    if args.mode != "evaluate" and len(shapes) != 1:
        parser.error("Diagnostics require exactly one Shape")
    if args.expert and args.expert_scratch is None:
        parser.error("Expert requires an isolated FlashInfer workspace")
    if args.mode == "profile" and (args.expert or args.ncu is None or not args.ncu.is_absolute()
                                   or not args.ncu_launch_cap or args.ncu_report is None):
        parser.error("Candidate profiling requires an NCU binary, launch cap and report path")
    sys.path.insert(0, str(args.worker_deps.resolve(strict=True)))
    torch.set_num_threads(2)
    device = torch.cuda.get_device_properties(0)
    if (device.major, device.minor) != (8, 9) or "RTX 4060 Laptop GPU" not in device.name:
        raise RuntimeError(f"Expected the RTX 4060 Laptop GPU, got {device.name}")
    before = telemetry()
    with torch.no_grad():
        if args.expert:
            worker = Expert(args.expert, args.expert_scratch, args.tensor_cores)
            rows = {shape: evaluate_shape(worker, shape, seeds, args.mode) for shape in shapes}
        else:
            with PagedWorker(args.candidate) as worker:
                rows = {shape: evaluate_shape(worker, shape, seeds, args.mode) for shape in shapes}
    passed = all(row["all_pass"] for row in rows.values())
    if args.mode == "profile" and passed:
        collect_profile(PagedWorker, args, inputs_for(SHAPES[shapes[0]], seeds[0], False))
    result = {"task": "hard_paged_decode_ada_bf16", "mode": args.mode, "shapes": rows,
              "all_pass": passed, "torch": torch.__version__, "cuda": torch.version.cuda, "device": device.name,
              "vram_mib": device.total_memory / 2**20, "candidate_worker_peak_allocated_mib": worker.peak_allocated_mib,
              "gpu_telemetry": {"columns": "name, temperature_C, power_W, sm_clock_MHz, memory_MiB, utilization_percent",
                                "before": before, "after": telemetry()}}
    if args.mode == "profile":
        result["profile_seed"] = seeds[0]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
