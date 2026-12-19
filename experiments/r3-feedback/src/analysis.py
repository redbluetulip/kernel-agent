import ast
import csv
import io
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .experiment_logger import atomic_text, file_hash, read_json, write_json


def csv_file(path, rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items() if k in fields})
    atomic_text(path, output.getvalue())


def code_features(code):
    """Review aids, not a validated classifier of optimization intent or correctness."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"ast_parseable": False}
    branches = []
    constants = []
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            expression = ast.unparse(node.test)
            if any(x in expression for x in ("shape", "M", "K", "N", "C", "H", "W")):
                branches.append(expression)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name) and (target.id.startswith("BLOCK") or target.id in ("num_warps", "num_stages")):
                    constants.append([target.id, node.value.value])
        if isinstance(node, ast.Call):
            calls.add(ast.unparse(node.func))
    return {"ast_parseable": True, "shape_related_branch_expressions": branches,
            "tile_assignments": constants, "autotune_present": any("autotune" in x for x in calls),
            "atomic_present": any("atomic" in x for x in calls), "call_names": sorted(calls)}


def analyze(output):
    output = Path(output)
    binding = read_json(output / "binding.json")
    config = read_json(output / "config_snapshot.json")
    selection = read_json(output / "frozen_selection_report.json")
    if file_hash(output / "frozen_selection_report.json") != binding["selection_report_sha256"]:
        raise ValueError("Frozen selection artifact differs")
    rows, shape_rows, mechanism_rows = [], [], []
    groups = defaultdict(list)
    threshold = 1 + config["experiment"]["analysis"]["effective_improvement"]
    for unit in binding["plan"]:
        directory = output / "units" / unit["id"]
        state = read_json(directory / "state.json") if (directory / "state.json").exists() else {"status": "pending"}
        result_path = directory / "evaluation/evaluation.json"
        result = read_json(result_path) if result_path.exists() else {}
        if state.get("evaluation_sha256") and file_hash(result_path) != state["evaluation_sha256"]:
            raise ValueError("Evaluation result changed on disk")
        row = dict(unit, **{k: v for k, v in state.items() if k not in unit})
        row.update(synthetic=binding["synthetic"], speedup=result.get("speedup"),
                   candidate_objective_ms=result.get("candidate_objective_ms"),
                   parent_objective_ms=result.get("parent_objective_ms"),
                   gpu_timed_ms=result.get("gpu_timed_ms"), evaluation_wall_seconds=result.get("wall_seconds"),
                   environment=result.get("environment"))
        completed = state["status"] in ("complete", "candidate_failure")
        row["effective_improvement"] = (state["status"] == "complete" and result.get("speedup", 0) >= threshold) if completed else None
        row["measurement_complete"] = completed
        rows.append(row)
        groups[(unit["task"], unit["checkpoint"], unit["condition"])].append(row)
        task = config["tasks"][unit["task"]]
        for sid, perf in result.get("per_shape", {}).items():
            shape_rows.append(dict(unit, shape=sid, in_cheap_subset=sid in task["cheap_shapes"],
                                   feedback_measured=(unit["condition"] == "full" or (unit["condition"] == "cheap_shape" and sid in task["cheap_shapes"])),
                                   candidate_ms=perf["candidate_ms"], parent_ms=perf["parent_ms"],
                                   speedup=perf["parent_ms"]/perf["candidate_ms"],
                                   candidate_blocks_ms=perf["candidate_block_medians_ms"], synthetic=binding["synthetic"]))
        path = directory / "candidate.py"
        features = code_features(path.read_text(encoding="utf-8")) if path.exists() else {}
        parent_path = output / "parents" / f"{unit['task']}__{unit['checkpoint']}.py"
        parent_features = code_features(parent_path.read_text(encoding="utf-8")) if parent_path.exists() else {}
        features["heuristic_change_labels"] = []
        if features.get("ast_parseable") and parent_features.get("ast_parseable"):
            for field, label in (("tile_assignments", "tile_parameters_changed"),
                                 ("shape_related_branch_expressions", "shape_related_branch_changed"),
                                 ("call_names", "operation_call_set_changed")):
                if features[field] != parent_features[field]:
                    features["heuristic_change_labels"].append(label)
            if ast.dump(ast.parse(path.read_text(encoding="utf-8"))) == ast.dump(ast.parse(parent_path.read_text(encoding="utf-8"))):
                features["heuristic_change_labels"].append("ast_identical_to_parent")
        if path.exists() and state.get("generated_code_sha256") and file_hash(path) != state["generated_code_sha256"]:
            raise ValueError("Candidate changed on disk")
        mechanism_rows.append(dict(unit, **features, synthetic=binding["synthetic"],
                                   transformation_type_manual="", shape_specialization_manual="", reviewer_notes="",
                                   annotation_status="HEURISTIC_UNVERIFIED"))
    group_report = []
    for (task, cp, condition), members in sorted(groups.items()):
        seed_order = config["experiment"]["generation_seeds"]
        members.sort(key=lambda r: seed_order.index(r["seed"]))
        known = [r for r in members if r["measurement_complete"]]
        success = sum(r.get("correctness") is True for r in members)
        unknown_correctness = sum(r.get("correctness") is None for r in members)
        improved = sum(r["effective_improvement"] is True for r in members)
        missing = len(members)-len(known)
        best, prefixes = 1.0, []
        for row in members:
            if row["status"] == "complete":
                best = max(best, row["speedup"])
            prefixes.append(best)
        group_report.append({"task": task, "checkpoint": cp, "condition": condition, "planned": len(members),
                             "resolved": len(known), "unresolved": missing, "correct_count": success,
                             "correctness_rate_bounds": [success/len(members), (success+unknown_correctness)/len(members)],
                             "effective_improvement_count": improved,
                             "effective_improvement_probability_bounds": [improved/len(members), (improved+missing)/len(members)],
                             "valid_candidate_speedups": [r["speedup"] for r in members if r["status"] == "complete"],
                             "best_of_four_with_parent_fallback": best, "best_prefix_seed_order": prefixes,
                             "best_is_lower_bound_if_unresolved": bool(missing)})
    contrasts = []
    for task in config["tasks"]:
        for cp in config["tasks"][task]["checkpoints"]:
            records = {r["condition"]: r for r in group_report if r["task"] == task and r["checkpoint"] == cp}
            if not any(r["unresolved"] for r in records.values()):
                full, cheap, none = [records[x] for x in ("full", "cheap_shape", "no_performance")]
                p = lambda x: x["effective_improvement_count"]/x["planned"]
                contrasts.append({"task": task, "checkpoint": cp, "cheap_minus_full_improvement_probability": p(cheap)-p(full),
                                  "cheap_minus_none_improvement_probability": p(cheap)-p(none),
                                  "cheap_minus_full_best_speedup": cheap["best_of_four_with_parent_fallback"]-full["best_of_four_with_parent_fallback"]})
    # Equal-weight task summaries, with checkpoints nested; no 48-independent-task standard errors.
    task_contrasts = []
    for task in config["tasks"]:
        sub = [r for r in contrasts if r["task"] == task]
        if len(sub) == 2:
            task_contrasts.append({"task": task, "mean_cheap_minus_full_probability": statistics.mean(r["cheap_minus_full_improvement_probability"] for r in sub),
                                   "mean_cheap_minus_none_probability": statistics.mean(r["cheap_minus_none_improvement_probability"] for r in sub)})
    report = {"synthetic": binding["synthetic"], "selection_prerequisite_met": selection["passed"] and not binding["synthetic"],
              "planned_units": len(rows), "effective_improvement_speedup_threshold": threshold,
              "groups": group_report, "checkpoint_contrasts": contrasts, "task_contrasts": task_contrasts,
              "claim": "No scientific inference from synthetic fixtures" if binding["synthetic"] else
                       "Exploratory estimates conditional on two tasks and static checkpoints; not a confirmed mechanism",
              "uncertainty": "Missingness bounds, not confidence intervals. No task-population p-value from two tasks.",
              "returned_models": sorted({r["returned_model"] for r in rows if r.get("returned_model")}),
              "system_fingerprints": sorted({r["system_fingerprint"] for r in rows if r.get("system_fingerprint")}),
              "limitations": ["Selection measured on narrow static pool, not future generated distribution",
                              "Feedback length, scope and noise remain competing explanations",
                              "Heuristic code labels require blinded manual review",
                              "Seed support is best effort; same numeric seed is not a matched response"]}
    directory = output / "analysis"
    csv_file(directory / "candidate_results.csv", rows, ["id", "task", "checkpoint", "condition", "seed", "synthetic", "status", "failure", "correctness", "measurement_complete", "effective_improvement", "speedup", "candidate_objective_ms", "parent_objective_ms", "requested_model", "returned_model", "system_fingerprint", "prompt_hash", "parent_code_sha256", "generated_code_sha256", "workload_hash", "token_usage", "estimated_api_cost", "provider_reported_cost", "request_wall_seconds", "evaluation_wall_seconds", "gpu_timed_ms", "environment"])
    csv_file(directory / "per_shape.csv", shape_rows, ["id", "task", "checkpoint", "condition", "seed", "shape", "in_cheap_subset", "feedback_measured", "candidate_ms", "parent_ms", "speedup", "candidate_blocks_ms", "synthetic"])
    csv_file(directory / "mechanism_review.csv", mechanism_rows, ["id", "task", "checkpoint", "condition", "seed", "synthetic", "heuristic_change_labels", "shape_related_branch_expressions", "tile_assignments", "autotune_present", "atomic_present", "call_names", "annotation_status", "transformation_type_manual", "shape_specialization_manual", "reviewer_notes"])
    write_json(directory / "generation_value_report.json", report)
    write_json(directory / "selection_fidelity_report.json", selection)
    title = "SYNTHETIC MOCK — 不得作科研解释" if binding["synthetic"] else "R3 探索性 Pilot 汇总"
    lines = [f"# {title}", "", report["claim"], "", "每行一个 task × checkpoint × condition；4 次生成不是 4 个独立任务。", "", "|task|checkpoint|condition|resolved/planned|有效改善概率范围|best speedup（含父候选）|", "|---|---|---|---|---|---|"]
    for row in group_report:
        lines.append(f"|{row['task']}|{row['checkpoint']}|{row['condition']}|{row['resolved']}/{row['planned']}|{row['effective_improvement_probability_bounds']}|{row['best_of_four_with_parent_fallback']:.4f}|")
    lines.extend(["", "范围反映未完成/基础设施缺失的最坏情况界限，不是统计置信区间。", "", "真实 R3 前提成立：" + str(report["selection_prerequisite_met"]), "", "尚未自动判定机制成立；需结合对照、逐 shape 表和人工代码审查。"])
    atomic_text(directory / "final_pilot_summary.md", "\n".join(lines) + "\n")
    return report
