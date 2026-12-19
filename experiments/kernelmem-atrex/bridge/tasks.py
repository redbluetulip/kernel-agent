"""Static task selection; never imports torch or executes input/forward functions."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

SUPPORTED = (
    "rms_norm", "fused_add_rms_norm", "layer_norm", "l2_norm",
    "silu_and_mul", "gated_rms_norm", "fused_qk_rmsnorm",
    "linear_sigmoid_mul", "moe_topk_gating_softmax", "moe_sum_reduce",
    "topk_filter", "causal_conv1d",
)
STARTER = SUPPORTED[:6]
MIB = 1024**2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(op: str, shape: dict) -> dict:
    k = shape["input_kwargs"]
    tensor_shapes = {}
    b = 2
    flops = 0
    if op in ("rms_norm", "fused_add_rms_norm", "gated_rms_norm"):
        n, h = k.get("token_count", k.get("rows")), k["hidden_size"]
        tensor_shapes = {"x": [n, h], "weight": [h]}
        if op == "fused_add_rms_norm":
            tensor_shapes["residual"] = [n, h]
        if op == "gated_rms_norm":
            tensor_shapes["z"] = [n, h]
    elif op in ("layer_norm", "silu_and_mul"):
        dims = k["shape"] or [1]
        tensor_shapes = {"x": dims}
        if op == "layer_norm":
            tensor_shapes.update(weight=[dims[-1]], bias=[dims[-1]])
    elif op == "l2_norm":
        tensor_shapes = {"x": [k["num_tokens"], k["hidden_size"]]}
        b = 4 if k.get("dtype") in ("float32", "float") else 2
    elif op == "fused_qk_rmsnorm":
        d = k.get("size_per_head", 128)
        tensor_shapes = {"hidden_states": [k["num_tokens"], (k["head_num"] + 2*k["kv_head_num"])*d], "q_weight": [d], "k_weight": [d]}
    elif op == "linear_sigmoid_mul":
        n, h, o = k["token_count"], k["hidden_size"], k["out_features"]
        tensor_shapes = {"hidden_states": [n,h], "weight": [o,h], "bias": [o], "post_mul_mat": [n,o]}
        flops = 2*n*h*o
    elif op == "moe_topk_gating_softmax":
        tensor_shapes = {"gating_output": [k["token_count"], k["num_experts"]]}
        b = 4
    elif op == "moe_sum_reduce":
        tensor_shapes = {"expert_outputs": [k["token_count"], k["top_k"], k["hidden_size"]]}
    elif op == "topk_filter":
        tensor_shapes = {"logits": [k["seq_len"], k["hidden_size"]]}
        b = 4
    elif op == "causal_conv1d":
        n, d, w = k["token_count"], k["dim"], k.get("width", 4)
        tensor_shapes = {"x": [d,n], "weight": [d,w], "bias": [d], "initial_state": [1,d,w-1]}
        flops = 2*n*d*w
    else:
        raise ValueError(f"No reviewed static estimator: {op}")
    inputs = b * sum(math.prod(s) for s in tensor_shapes.values())
    # Conservative planning envelope: independent input clones, FP32 intermediates,
    # multiple outputs and comparison buffers + 512 MiB library/workspace reserve.
    # This is not a measured peak or a guarantee for arbitrary generated kernels.
    return {"tensor_shapes": tensor_shapes, "input_bytes": inputs,
            "estimated_peak_bytes": 512*MIB + 24*inputs, "estimated_flops": flops}


def generate_task(operator_dir: Path, shape_id: str, target: Path) -> None:
    shapes = json.loads((operator_dir / "shapes.json").read_text())
    spec = shapes[shape_id]
    ref = (operator_dir / "reference.py").read_text()
    inp = (operator_dir / "input.py").read_text()
    # Retain the exact reference and input implementations; only add the legacy
    # KernelMem entry points and the single selected, original shape constants.
    module = ast.parse(ref)
    model = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "Model")
    forward = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    names = [a.arg for a in forward.args.args if a.arg != "self"]
    suffix = f'''
# AtrexBench local subset: {operator_dir.name}, original shape_id={shape_id}
ATREX_OPERATOR = {operator_dir.name!r}
ATREX_SHAPE_ID = {shape_id!r}
ATREX_INIT_KWARGS = {spec['init_kwargs']!r}
ATREX_INPUT_KWARGS = {spec['input_kwargs']!r}
ATREX_FORWARD_ORDER = {names!r}

def get_init_inputs():
    return dict(ATREX_INIT_KWARGS)

def get_inputs():
    values = _make_inputs(**ATREX_INPUT_KWARGS)
    return [values[name] for name in ATREX_FORWARD_ORDER]
'''
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ref + "\n\n" + inp + suffix, encoding="utf-8")


def select_tasks(root: Path, config: dict) -> dict:
    data = root / "atrex-bench" / "data"
    inventory, selected = [], []
    for op_dir in sorted(data.iterdir()):
        shape_path = op_dir / "shapes.json"
        if not shape_path.is_file():
            continue
        shapes = json.loads(shape_path.read_text())
        metadata = json.loads((op_dir / "metadata.json").read_text())
        eligible = []
        for sid, spec in shapes.items():
            row = {"operator": op_dir.name, "operator_id": metadata["id"],
                   "shape_id": sid, "dtype": metadata.get("dtype"), **spec,
                   "status": "deferred", "reason": "reference path/input estimator not reviewed for this initial local subset"}
            if op_dir.name in SUPPORTED:
                row.update(estimate(op_dir.name, spec))
                if row["input_bytes"] > config["max_input_mib"]*MIB:
                    row.update(status="excluded", reason="input memory exceeds local 64 MiB planning cap")
                elif row["estimated_peak_bytes"] > config["max_estimated_peak_mib"]*MIB:
                    row.update(status="excluded", reason="conservative peak memory estimate exceeds local budget")
                elif row["estimated_flops"] > config["max_gemm_flops"]:
                    row.update(status="excluded", reason="reference arithmetic workload exceeds local planning cap")
                else:
                    row.update(status="eligible_not_selected", reason="eligible; three representative sizes sampled per operator")
                    eligible.append(row)
            inventory.append(row)
        if eligible:
            eligible.sort(key=lambda r: (r["input_bytes"], int(r["shape_id"])))
            # Deduplicate equivalent workload sizes, retaining original shape IDs.
            unique = {r["input_bytes"]: r for r in reversed(eligible)}
            pool = sorted(unique.values(), key=lambda r: r["input_bytes"])
            # Geometric size targets give a useful small/medium/large spread.
            lo, hi = pool[0]["input_bytes"], pool[-1]["input_bytes"]
            picks = []
            for target_size in (lo, math.sqrt(lo*hi), hi):
                choices = [r for r in pool if r not in picks]
                if choices:
                    picks.append(min(choices, key=lambda r: abs(math.log(max(r["input_bytes"],1)/max(target_size,1)))))
            for row in picks:
                row.update(status="selected", reason="small/medium/large representative within static local limits")
                row["task_name"] = f"{row['operator']}__shape_{row['shape_id']}"
                row["source_hashes"] = {name: sha256(op_dir/name) for name in ("reference.py","input.py","shapes.json","metadata.json")}
                selected.append(row)
                generate_task(op_dir, row["shape_id"], root/"tasks"/(row["task_name"]+".py"))
    selected.sort(key=lambda r: (SUPPORTED.index(r["operator"]), r["input_bytes"]))
    starter = [r["task_name"] for op in STARTER for r in [s for s in selected if s["operator"] == op][:2]]
    smoke = [r["task_name"] for r in selected if r["operator"] == "rms_norm"][:1]
    result = {"schema_version": 1, "selection_method": "static_only_no_kernel_execution",
              "benchmark_label": "AtrexBench local-small subset, one original shape per optimization task",
              "peak_estimate_formula": "512 MiB + 24 * input_bytes; not measured",
              "suites": {"smoke": smoke, "starter": starter, "local-small": [r["task_name"] for r in selected]},
              "tasks": selected, "inventory": inventory}
    (root/"task_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
