"""Real GPU execution entry point. Never imported or invoked by mock paths."""
import os
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

from .environment import exclusive_gpu_check, gpu_environment
from .evaluator import objective
from .experiment_logger import lock, read_json, write_json
from .harness_adapter import load_module, load_timer
from .references import make_inputs, reference


class WrongAnswer(Exception):
    pass


def execute(req):
    out = Path(req["output"])
    stage = {"phase": "setup", "owner": "infrastructure"}
    environment = None
    checks = []
    suite_complete = False
    start = time.monotonic()
    def mark(phase, owner="infrastructure", **extra):
        stage.clear()
        stage.update(phase=phase, owner=owner, **extra)
        write_json(out / "stage.json", stage)
    try:
        mark("setup")
        import torch
        environment = gpu_environment()
        lock_root = Path(os.environ.get("R3_GPU_LOCK_DIR", tempfile.gettempdir()))
        with lock(lock_root / ("r3-" + environment["gpu_uuid"] + ".lock")):
            if req["evaluation"]["require_exclusive_gpu"]:
                exclusive_gpu_check(environment["gpu_uuid"])
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            timer = load_timer(req["harness_root"])
            funcs = {}
            for owner in ("parent", "candidate"):
                mark("import_compile", owner)
                funcs[owner] = load_module(req[owner], "_r3_" + owner).kernel_function
            task, ev = req["task"], req["evaluation"]
            def verify(owner, args, expected, **case):
                mark("compile_correctness", owner, **case)
                before = [a.clone() for a in args]
                actual = funcs[owner](*args)
                torch.cuda.synchronize()
                if not isinstance(actual, torch.Tensor) or actual.shape != expected.shape or actual.dtype != expected.dtype or actual.device != expected.device:
                    raise WrongAnswer("Output type/shape/dtype/device mismatch")
                if not all(torch.equal(a, b) for a, b in zip(args, before)):
                    raise WrongAnswer("Input mutation")
                if actual.data_ptr() in {a.data_ptr() for a in args}:
                    raise WrongAnswer("Output aliases input")
                if not bool(torch.isfinite(actual).all()) or not torch.allclose(actual, expected, atol=task["atol"], rtol=task["rtol"]):
                    error = (actual.float() - expected.float()).abs().max().item()
                    raise WrongAnswer(f"Numerical mismatch, max_abs_error={error}")
            for shape in task["shapes"]:
                for seed in ev["correctness_seeds"]:
                    for pattern in ev["correctness_patterns"]:
                        mark("reference_input", "infrastructure", shape=shape["id"])
                        args = make_inputs(req["task_id"], shape["dims"], seed, pattern, "cuda:0")
                        expected = reference(req["task_id"], args)
                        for owner in ("parent", "candidate"):
                            verify(owner, args, expected, shape=shape["id"], seed=seed, pattern=pattern)
                        checks.append({"shape": shape["id"], "seed": seed, "pattern": pattern, "pass": True})
                        del args, expected
            suite_complete = True
            rows = {}
            rng = random.Random(req["seed"])
            shapes = [s for s in task["shapes"] if not req["subset"] or s["id"] in req["subset"]]
            rng.shuffle(shapes)
            for shape in shapes:
                mark("benchmark_input")
                args = make_inputs(req["task_id"], shape["dims"], ev["benchmark_seed"], "normal", "cuda:0")
                expected = reference(req["task_id"], args)
                samples = {"parent": [], "candidate": []}
                for block in range(ev["blocks"]):
                    owners = ["parent", "candidate"]
                    rng.shuffle(owners)
                    for owner in owners:
                        mark("benchmark", owner, shape=shape["id"], block=block)
                        raw = timer(funcs[owner], args, num_warmup=ev["warmup"], num_trials=ev["trials_per_block"],
                                    clear_cache=ev["clear_l2_cache"], device="cuda:0")
                        if not raw or any(t <= 0 or not __import__('math').isfinite(t) for t in raw):
                            mark("invalid_timer", "infrastructure")
                            raise RuntimeError("Nonpositive/nonfinite CUDA timings")
                        samples[owner].append(raw)
                        # Verify timing repetitions did not mutate inputs or change output validity.
                        fresh = make_inputs(req["task_id"], shape["dims"], ev["benchmark_seed"], "normal", "cuda:0")
                        if not all(torch.equal(a, b) for a, b in zip(args, fresh)):
                            raise WrongAnswer("Input mutation during timing")
                        verify(owner, args, expected, shape=shape["id"], seed=ev["benchmark_seed"], pattern="normal_post_timing")
                        del fresh
                row = {}
                for owner in ("parent", "candidate"):
                    meds = [statistics.median(x) for x in samples[owner]]
                    row[owner + "_raw_ms"] = samples[owner]
                    row[owner + "_block_medians_ms"] = meds
                    row[owner + "_ms"] = statistics.median(meds)
                rows[shape["id"]] = row
                del args, expected
            mark("final_environment")
            if ev["require_exclusive_gpu"]:
                exclusive_gpu_check(environment["gpu_uuid"])
            cobj, pobj = objective(rows, task), objective(rows, task, "parent_ms")
            result = {"status": "success", "correctness": True, "checks": checks, "per_shape": rows,
                      "candidate_objective_ms": cobj, "parent_objective_ms": pobj, "speedup": pobj/cobj,
                      "gpu_timed_ms": sum(sum(sum(b) for b in r[o+"_raw_ms"]) for r in rows.values() for o in ("parent", "candidate")),
                      "gpu_total_time": None, "clear_l2_cache": ev["clear_l2_cache"]}
    except Exception as exc:
        name = type(exc).__name__
        infra = stage.get("owner") != "candidate"
        # An event/cache/driver failure is not automatically evidence of a bad candidate.
        # Correctness-stage OOM is attributable; timing-stage OOM remains infra/ambiguous.
        if stage.get("phase") == "benchmark" and not isinstance(exc, WrongAnswer):
            infra = True
        if name in ("ModuleNotFoundError", "ImportError") and stage.get("phase") == "setup":
            infra = True
        failure = "correctness" if isinstance(exc, WrongAnswer) else "cuda_oom" if "OutOfMemory" in name else "compile" if "Compilation" in name or "OutOfResources" in name else "runtime_or_benchmark"
        result = {"status": "infrastructure_failure" if infra else "candidate_failure", "failure": failure,
                  "exception_type": name, "detail": str(exc)[:5000], "stage": dict(stage),
                  "correctness": (True if suite_complete else None) if infra else False, "completed_checks": checks}
    result.update(environment=environment, synthetic=False, worker_wall_seconds=time.monotonic()-start)
    write_json(out / "worker_result.json", result)
    return result


if __name__ == "__main__":
    execute(read_json(sys.argv[1]))
