"""Use the pinned AtrexBench validator and eager timer inside KernelMem's loop."""
from __future__ import annotations

import ast
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def task_constants(path: Path) -> dict:
    result = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("ATREX_"):
                    result[target.id] = ast.literal_eval(node.value)
    if not {"ATREX_OPERATOR", "ATREX_SHAPE_ID"} <= result.keys():
        raise ValueError("Expected a generated AtrexBench task with explicit operator/shape identity")
    return result


def candidate_for_atrex(test_py: Path, out_dir: Path) -> Path:
    source = test_py.read_text(encoding="utf-8")
    tree = ast.parse(source)
    if not any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in tree.body):
        raise ValueError("KernelMem candidate must define ModelNew")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "candidate_atrex.py"
    path.write_text(source + "\n\n# AtrexBench public class name adapter.\nModel = ModelNew\n", encoding="utf-8")
    return path


def latency_stats(result) -> dict:
    if result.error:
        raise RuntimeError(result.error)
    times = [s.end_to_end_time_ms for s in result.samples]
    if not times or any(t is None or not math.isfinite(t) or t <= 0 for t in times):
        raise RuntimeError("AtrexBench produced no valid positive latency samples")
    return {"avg": sum(times)/len(times), "min": min(times), "max": max(times), "all": times}


def validate_interface(reference: Path, candidate: Path, shape_id: str, device: str) -> dict:
    """Enforce exact structure/dtype/device before the upstream numeric checks.

    Some older Atrex metadata omits mutates_inputs, which disables its strict
    dtype check. Compare with actual reference outputs to support shape-specific
    dtype variants without changing upstream metadata or numerical tolerances.
    """
    import torch
    from atrex_bench.eval._runtime import (instantiate_model_pair, load_shape_spec,
        load_shape_call_inputs, clone_model_inputs, deterministic_input_seed,
        seed_all_input_rngs, get_device)
    from atrex_bench.eval._timeout import candidate_timeout
    dev=get_device(device)
    pair=instantiate_model_pair(reference,candidate,dev,module_prefix="kernelmem_interface",
                                shape_id=shape_id,candidate_timeout_s=600)
    shape=load_shape_spec(reference,shape_id)
    seed_all_input_rngs(deterministic_input_seed("correctness",shape_id,0))
    inputs=load_shape_call_inputs(pair.input_module,shape,dev)
    reference_inputs=clone_model_inputs(inputs)
    candidate_inputs=clone_model_inputs(inputs)
    receipts=[]
    def visit(ref,test,path="output"):
        if type(ref) is not type(test):
            raise ValueError(f"Output structure/type mismatch at {path}: {type(ref).__name__} != {type(test).__name__}")
        if isinstance(ref,torch.Tensor):
            if ref.dtype != test.dtype or ref.shape != test.shape or ref.device != test.device:
                raise ValueError(f"Output dtype/shape/device mismatch at {path}: expected {ref.dtype}/{tuple(ref.shape)}/{ref.device}, got {test.dtype}/{tuple(test.shape)}/{test.device}")
            receipts.append({"path":path,"dtype":str(ref.dtype),"shape":list(ref.shape),"device":str(ref.device)})
        elif isinstance(ref,dict):
            if ref.keys()!=test.keys():
                raise ValueError(f"Output dictionary keys mismatch at {path}")
            for key in ref:
                visit(ref[key],test[key],f"{path}.{key}")
        elif isinstance(ref,(list,tuple)):
            if len(ref)!=len(test):
                raise ValueError(f"Output length mismatch at {path}")
            for index,(a,b) in enumerate(zip(ref,test)):
                visit(a,b,f"{path}[{index}]")
        elif not isinstance(ref,(bool,int,float,type(None))):
            raise ValueError(f"Unsupported output type at {path}")
    with torch.inference_mode(), candidate_timeout(600):
        ref_out=pair.reference_model(*reference_inputs.args,**reference_inputs.kwargs)
        test_out=pair.candidate_model(*candidate_inputs.args,**candidate_inputs.kwargs)
        visit(ref_out,test_out)
    return {"status":"passed","outputs":receipts}


def compare_and_bench(ref_py, test_py, device_idx=0, warmup=10, repeat=50, tol=0.01, **_):
    # Called only inside the explicitly launched experiment's subprocess.
    from atrex_bench.eval.correctness import check_correctness
    from atrex_bench.eval.performance import benchmark_performance
    config = json.loads((ROOT/"config.json").read_text())
    spec = task_constants(Path(ref_py))
    reference = ROOT/"atrex-bench"/"data"/spec["ATREX_OPERATOR"]/"reference.py"
    test_py = Path(test_py).resolve()
    out_dir = test_py.parent.parent/"evaluation"/"atrex"/test_py.stem
    candidate = candidate_for_atrex(test_py, out_dir)
    common = {"shape_id": spec["ATREX_SHAPE_ID"], "device": f"cuda:{device_idx}",
              "atol": config["atol"], "rtol": config["rtol"], "candidate_timeout_s": 600}
    try:
        interface=validate_interface(reference,candidate,spec["ATREX_SHAPE_ID"],f"cuda:{device_idx}")
    except Exception as exc:
        (out_dir/"interface.json").write_text(json.dumps({"status":"failed","error":str(exc)},indent=2))
        raise
    (out_dir/"interface.json").write_text(json.dumps(interface,indent=2))
    correctness = check_correctness(reference, candidate,
                                    num_correctness_cases=config["correctness_cases"], **common)
    (out_dir/"correctness.json").write_text(json.dumps(asdict(correctness), indent=2), encoding="utf-8")
    if correctness.status != "passed":
        raise RuntimeError("AtrexBench correctness failed:\n" + json.dumps(asdict(correctness), ensure_ascii=False))
    perf_args = dict(common, warmup_iters=warmup, bench_iters=repeat,
                     benchmark_mode=config["benchmark_mode"], perf_timeout_s=300,
                     collect_kernel_events=False)
    # Both timings use this GPU and the same AtrexBench measurement policy.
    # No cross-device production_performance value from metadata participates.
    baseline = benchmark_performance(reference, reference, **perf_args)
    test = benchmark_performance(candidate, reference, **perf_args)
    for name, receipt in (("reference_performance", baseline), ("candidate_performance", test)):
        (out_dir/(name+".json")).write_text(json.dumps(asdict(receipt), indent=2), encoding="utf-8")
    return {"timestamp": datetime.now(timezone.utc).isoformat(),
            "reference_file": str(reference), "candidate_file": str(test_py),
            "operator": spec["ATREX_OPERATOR"], "shape_id": spec["ATREX_SHAPE_ID"],
            "ref_latency_ms": latency_stats(baseline), "test_latency_ms": latency_stats(test),
            "correctness_status": correctness.status, "correctness_receipt": str(out_dir/"correctness.json"),
            "atol": config["atol"], "rtol": config["rtol"], "benchmark_mode": config["benchmark_mode"],
            "score_definition": "local eager PyTorch reference mean latency / candidate mean latency"}
