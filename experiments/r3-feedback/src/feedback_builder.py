import json

from .references import reference_text

SYSTEM_PROMPT = """You are optimizing a GPU kernel for the declared weighted workload.
Return exactly one complete Python module in one ```python fenced block, exporting kernel_function.
Use Triton for numerical computation. Torch is allowed only for allocation, dtype/device metadata,
and shape/stride/view handling. Do not modify inputs. Do not read files, environment, clocks, logs,
or network, invoke processes, use persistent output caches, or change tests/timing code.
You have no tools. This is one independent attempt from the supplied fixed parent.
Optimize the declared full objective while preserving the entire correctness contract.
Do not assume unmeasured shapes have the same behavior as measured shapes."""


def performance_block(condition, task, measurements):
    if condition == "no_performance":
        return "Performance feedback withheld. No latency or speedup observations are provided."
    ids = [s["id"] for s in task["shapes"]]
    measured = ids if condition == "full" else task["cheap_shapes"]
    rows = []
    for sid in ids:
        if sid in measured:
            row = measurements["per_shape"][sid]
            rows.append({"shape_id": sid, "status": "measured", "median_ms": row["candidate_ms"],
                         "block_medians_ms": row["candidate_block_medians_ms"]})
        else:
            rows.append({"shape_id": sid, "status": "unmeasured"})
    return json.dumps({"scope": "full" if condition == "full" else "subset_only_not_full_workload",
                       "metric": "cold-cache CUDA event latency, milliseconds" if measurements["clear_l2_cache"] else "CUDA event latency, milliseconds",
                       "shapes": rows}, sort_keys=True)


def build_messages(task_id, task, parent_code, condition, measurements, hardware):
    # Only performance_block may depend on condition. No run IDs or seeds in model context.
    common = {"task": task_id, "semantics": task["semantics"], "dtype": task["dtype"],
              "layout": task["layout"], "atol": task["atol"], "rtol": task["rtol"],
              "shapes": task["shapes"], "reference": reference_text(task_id),
              "objective": "Minimize sum(shape probability * median latency_ms) across all listed shapes.",
              "correctness": "Parent passed the same full-workload finite-input correctness suite. Output has reference shape/dtype/device; inputs remain unchanged.",
              "hardware": hardware}
    user = ("CONTRACT\n" + json.dumps(common, sort_keys=True) + "\nPARENT\n```python\n" +
            parent_code + "\n```\nPERFORMANCE_FEEDBACK\n" + performance_block(condition, task, measurements))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
