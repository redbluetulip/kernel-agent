"""Summarize retained run records into the experiment's analysis directory."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

BATCH = Path(__file__).resolve().parent
DEFAULT_RUNTIME = Path("/path/to/runtime/experiments") / BATCH.name / "attempt-03"


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def verification_summary(final):
    receipt = final.get("independent_verification") or {}
    scope = receipt.get("scope") or {}
    coverage = receipt.get("coverage") or {}
    shapes = scope.get("shape_ids")
    confirmed = sorted(s for s in shapes if coverage.get(s, {}).get("coverage_confirmed") is True) if shapes else None
    selected = final.get("selected") or {}
    return {
        "status": final.get("status"),
        "selected_candidate_id": selected.get("candidate_id"),
        "selected_submission_id": selected.get("submission_id"),
        "selected_evaluation_id": selected.get("evaluation_id"),
        "selected_search_log_score": final.get("selected_log_score"),
        "evaluation_id": receipt.get("evaluation_id"),
        "artifacts": receipt.get("artifacts"),
        "measurement_state": receipt.get("measurement_state"),
        "evaluation_status": receipt.get("status"),
        "error": receipt.get("error"),
        "numerical_pass": receipt.get("numerical_pass"),
        "implementation_check": receipt.get("implementation_check"),
        "source_verified": receipt.get("source_verified"),
        "seeds": scope.get("seeds"),
        "expected_shapes": len(shapes) if shapes else None,
        "confirmed_shapes": len(confirmed) if confirmed is not None else None,
        "unconfirmed_shape_ids": sorted(set(shapes) - set(confirmed)) if confirmed is not None else None,
    }


def allocation_summary(path, call, workers):
    record = path / call["record"]
    context = read(record / "context.json") or {}
    prompt_file = record / "prompt.txt"
    experience = context.get("experiences")
    supplied = None if experience is None else {entry["id"] for entry in experience["entries"]}
    assignments = []
    for assignment in (call.get("output") or {}).get("assignments", []):
        prefix = f"{assignment['slot']}:"
        linked = [
            {"task_id": worker["task_id"], "worker_status": worker.get("status"),
             "submission_ids": worker["submission_ids"]}
            for worker in workers if worker["round_id"] == call["round_id"]
            and any(p.startswith(prefix) for p in worker["task"].get("proposal_ids", []))
        ]
        assignments.append({**assignment, "linked_dispatches": linked})
    return {
        "round_id": call["round_id"],
        "allocation_record": call["record"],
        "status": call.get("status"),
        "prompt_sha256": sha256(prompt_file.read_bytes()).hexdigest() if prompt_file.is_file() else None,
        "experience_version": context.get("experience_version"),
        "experience_ids_supplied": sorted(supplied) if supplied is not None else None,
        "assignments": assignments,
    }


def summarize(path):
    run = read(path / "execution.json")
    if run is None:
        return None
    final = read(path / "final.json") or {}
    verification = final.get("independent_verification") or {}
    snapshot = read(path / "extension/snapshot.json") or {}
    learning = snapshot.get("learning") or {}
    costs = defaultdict(Counter)
    workers = run.get("workers", [])
    for worker in workers:
        costs["worker"].update(worker.get("usage", {}))
    uses, allocation = [], []
    for call in run.get("calls", []):
        costs[call["role"]].update(call.get("usage", {}))
        if call["role"] != "allocator":
            continue
        row = allocation_summary(path, call, workers)
        allocation.append(row)
        supplied = row["experience_ids_supplied"]
        if supplied is None:
            continue
        for assignment in row["assignments"]:
            uses.append({"round_id": call["round_id"], "slot": assignment["slot"],
                         "supplied": supplied, "cited": sorted(set(supplied).intersection(assignment["evidence_ids"])),
                         "allocation_record": call["record"], "linked_dispatches": assignment["linked_dispatches"]})
    summary = {"path": str(path), "run_id": run["execution_id"], "task_id": run["task_id"], "status": run["status"],
               "stop_reason": run.get("stop_reason"), "rounds": len(run.get("rounds", [])),
               "search_cost": run.get("used", {}), "tokens_by_role": dict(costs),
               "allocation_mode": snapshot.get("mode"), "allocation_rounds": allocation,
               "learning_version": learning.get("version"), "experience_citations": uses,
               "final_gpu_seconds": verification.get("gpu_seconds"), "final_queue_seconds": verification.get("queue_seconds"),
               "final_record": str(path / "final.json") if final else None,
               "verification": verification_summary(final) if final else None}
    if final.get("status") == "verified":
        measured = verification["latencies_us"]
        rule = final["rule"]
        weights = rule["weights"]
        ratios = {shape: rule["reference_us"][shape] / duration for shape, duration in measured.items()}
        summary.update(shape_us=measured, shape_speedup=ratios, worst_shape=min(ratios, key=ratios.get),
                       geomean=math.exp(math.fsum(weights[s] * math.log(ratios[s]) for s in weights) / math.fsum(weights.values())))
    return summary


def markdown(rows, learning):
    lines = ["# 实验结果汇总", "", "| 运行 | 状态 | 轮数 | 有效搜索秒 | 非缓存输入加输出 token | 终验几何平均加速 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, row in rows.items():
        cost = row["search_cost"]
        elapsed = cost.get("active_seconds")
        seconds = f"{elapsed:.1f}" if elapsed is not None else "—"
        score = f"{row['geomean']:.3f}×" if "geomean" in row else "—"
        lines.append(f"| {name} | {row['status']} | {row['rounds']} | {seconds} | {cost.get('budget_tokens', '—')} | {score} |")
    if not rows:
        lines.extend(("", "尚未找到已启动的搜索运行。"))
    failures = [(name, row["verification"]) for name, row in rows.items()
                if row["verification"] and row["verification"]["status"] == "verification_failed"]
    if failures:
        lines.extend(("", "## 终验失败", ""))
        for name, record in failures:
            status = record["evaluation_status"] or "未知"
            ident = record["evaluation_id"] or "未知"
            expected, confirmed = record["expected_shapes"], record["confirmed_shapes"]
            coverage = f"。确认覆盖 {confirmed}/{expected} 个 Shape" if confirmed is not None else ""
            lines.append(f"- `{name}` 的终验回执为 `{status}`{coverage}。评测 ID 为 `{ident}`。")
    if learning:
        lines.extend(("", "## 跨任务学习", ""))
        for name, record in learning.items():
            version = record.get("version") or "未发布"
            lines.append(f"- `{name}` 版本 `{version}`。")
            if not record.get("version") and record.get("reason"):
                lines.append(f"  学习角色给出的原因为 {record['reason']}")
    lines.extend(("", "终验回执、逐 Shape 结果、按角色 token、分配记录和证据路径见 [summary.json](summary.json)。"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--output", type=Path, default=BATCH / "analysis")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    rows = {}
    for folder in sorted(runtime.glob("runs/*")):
        row = summarize(folder)
        if row is not None:
            rows[folder.relative_to(runtime).as_posix()] = row
    learning = {path.parent.name: read(path) for path in sorted(runtime.glob("learning/*/learning-result.json"))}
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"runtime_root": str(runtime), "runs": rows, "learning": learning}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / "summary.md").write_text(markdown(rows, learning), encoding="utf-8")


if __name__ == "__main__":
    main()
