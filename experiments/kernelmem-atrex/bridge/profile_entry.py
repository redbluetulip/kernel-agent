"""Profiling target for a single AtrexBench shape, invoked only by an experiment."""
import argparse
import importlib.util
from pathlib import Path


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(default_ref="ref_0.py", default_test="test_kernel_0.py"):
    import torch
    from bridge.evaluator import task_constants
    from atrex_bench.eval._runtime import deterministic_input_seed, seed_all_input_rngs
    p = argparse.ArgumentParser()
    p.add_argument("--test", default=default_test)
    p.add_argument("--ref", default=default_ref)
    p.add_argument("--device-idx", type=int, default=0)
    p.add_argument("--repeat", type=int, default=10)
    args = p.parse_args()
    torch.cuda.set_device(args.device_idx)
    spec = task_constants(Path(args.ref))
    seed_all_input_rngs(deterministic_input_seed("performance", spec["ATREX_SHAPE_ID"]))
    ref = _load(Path(args.ref), "profile_reference")
    candidate = _load(Path(args.test), "profile_candidate")
    model = candidate.ModelNew(**ref.ATREX_INIT_KWARGS).cuda().eval()
    inputs = ref._make_inputs(**ref.ATREX_INPUT_KWARGS)
    with torch.inference_mode():
        # Capture only one warmed forward for NCU/NSYS. Warmup/compilation/input
        # generation must not inflate the launch count supplied to the rules.
        for _ in range(args.repeat):
            model(**inputs)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range("kernelmem_forward"):
            model(**inputs)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
