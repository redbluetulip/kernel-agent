"""Verify the six prespecified live runs and summarize frozen-reference B/A speedups."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys

from prepare import ORDER, PREPARED, STUDY, assemble

sys.path.insert(0, str(STUDY.parents[1] / "experiment-tools"))
from shape_harness.batch import candidate_failure, verify_complete
from shape_harness.config import load_config, validate_config
from shape_harness.evaluation import normalize_result
from shape_harness.storage import canonical_hash, read_json


def close(a, b):
    return type(a) in (int, float) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def audit_original_shape(shape, result, seeds, config):
    checks = result["checks"]
    if ([c["seed"] for c in checks] != seeds or
            any(c["all_pass"] is not True or c["inputs_unchanged"] is not True for c in checks)):
        raise ValueError(f"Missing independent correctness checks for {shape}")
    times = result["candidate"]["samples_us"]
    if (result["candidate"]["windows"] != "A-B-B-A" or len(times) != 20 or
            any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in times)):
        raise ValueError(f"Missing scheduled ABBA timing samples for {shape}")
    return median(times)


def complete_scores(root, config, state, audit_shape=audit_original_shape):
    verify_complete(root, config, state)
    shape_ids = config["task"]["shape_ids"]
    refs = config["task"]["reference_us"]
    weights = config["task"]["weights"]
    measurements = {s: [] for s in shape_ids}
    repetitions = []
    records = state["validation"]
    if ([r for r in state["evaluations"] if r["phase"] == "final"] != records or
            len({r["id"] for r in records}) != len(records)):
        raise ValueError("Final evaluation IDs or ledger rows are inconsistent")
    for record in records:
        folder = root / "evaluations" / record["id"]
        if folder.resolve() != (root / record["record"]).resolve():
            raise ValueError("Final evaluation directory disagrees with the ledger ID")
        invocation = read_json(folder / "invocation.json")
        outcome = read_json(folder / "outcome.json")
        raw = read_json(folder / "evaluation.json")
        status, values, _ = normalize_result(raw, shape_ids)
        if (invocation["phase"] != "final" or invocation["shape_ids"] != shape_ids or
                invocation["seeds"] != config["evaluator"]["final_seeds"] or
                outcome.get("synthetic") is True or raw.get("synthetic") is True or
                outcome.get("returncode") != 0 or status != "ok" or raw.get("task") != config["task"]["id"] or
                outcome["raw_result"] != raw or outcome["latencies_us"] != values or record["latencies_us"] != values):
            raise ValueError("Raw evaluation, invocation or normalized timings disagree")
        for s in shape_ids:
            shape_result = raw["shapes"][s]
            if not close(audit_shape(s, shape_result, invocation["seeds"], config), values[s]):
                raise ValueError(f"Recorded candidate latency does not match the scheduled timing samples for {s}")
            measurements[s].append(math.log(refs[s]) - math.log(values[s]))
        repetitions.append(sum(weights[s] * measurements[s][-1] for s in shape_ids))
    overall = math.exp(sum(repetitions) / len(repetitions))
    final = read_json(root / "final.json")
    if (final["used"] != state["used"] or final["stop_reason"] != state["stop_reason"] or
            len(final["final_log_scores"]) != len(repetitions) or
            not all(close(a, b) for a, b in zip(final["final_log_scores"], repetitions)) or
            not close(final["final_geomean_speedup"], overall)):
        raise ValueError("Final summary disagrees with independently recomputed scores or cost")
    per_shape = {s: math.exp(sum(values) / len(values)) for s, values in measurements.items()}
    worst = min(per_shape, key=per_shape.get)
    return {"geomean_speedup": overall, "shape_speedup": per_shape, "worst_shape": worst,
            "worst_shape_speedup": per_shape[worst], "source_sha256": final["source_sha256"]}


def search_checkpoints(root, config, state, audit_shape=None):
    """Report programs measured by each effective-time checkpoint, using search data only."""
    deadline = config["limits"]["max_active_seconds"]
    duration = state["search_active_seconds"]
    if type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid effective search duration")
    goal_completed = config["agent"].get("native_goal") and state["stop_reason"] == "goal_complete"
    if not goal_completed and (state["stop_reason"] != "active_time_cap" or duration < deadline):
        raise ValueError("A terminal search has no evidence of its expected stopping condition")
    records = [row for row in state["evaluations"] if row["phase"] == "search"]
    for record in records:
        elapsed = record["search_active_seconds"]
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid search evaluation time")
        if record["all_pass"] and elapsed > deadline:
            raise ValueError("Candidate admitted after the effective search deadline")
        if record["all_pass"]:
            folder = root / "evaluations" / record["id"]
            evidence = read_json(folder / "outcome.json")
            if (evidence["all_pass"] is not True or evidence["search_active_seconds"] != elapsed
                    or evidence["source_sha256"] != record["source_sha256"] or evidence["latencies_us"] != record["latencies_us"]):
                raise ValueError("Archived search measurement disagrees with its completion evidence")
            if audit_shape is not None:
                invocation = read_json(folder / "invocation.json")
                raw = read_json(folder / "evaluation.json")
                shapes = config["task"]["shape_ids"]
                seeds = config["evaluator"]["search_seeds"]
                status, values, _ = normalize_result(raw, shapes)
                if (invocation["phase"] != "search" or invocation["shape_ids"] != shapes or invocation["seeds"] != seeds or
                        evidence.get("synthetic") is True or raw.get("synthetic") is True or
                        evidence.get("returncode") != 0 or status != "ok" or raw.get("task") != config["task"]["id"] or
                        evidence["raw_result"] != raw or values != record["latencies_us"]):
                    raise ValueError("Raw search evaluation, invocation or normalized timings disagree")
                for shape in shapes:
                    if not close(audit_shape(shape, raw["shapes"][shape], seeds, config), values[shape]):
                        raise ValueError(f"Recorded search latency does not match the timing samples for {shape}")
    if state["selected_id"] and not any(r.get("candidate_id") == state["selected_id"] and r["all_pass"] for r in records):
        raise ValueError("Frozen submission has no eligible search measurement")
    records.sort(key=lambda r: (r["search_active_seconds"], r["id"]))
    checkpoints = {}
    best, seen, count = None, set(), 0
    refs = config["task"]["reference_us"]
    weights = config["task"]["weights"]
    for minutes in range(30, max(120, int(deadline) // 60) + 1, 30):
        while count < len(records) and records[count]["search_active_seconds"] <= minutes * 60:
            record = records[count]
            count += 1
            if record["all_pass"] and record["source_sha256"] not in seen:
                seen.add(record["source_sha256"])
                times = record["latencies_us"]
                score = math.exp(sum(w * (math.log(refs[s]) - math.log(times[s])) for s, w in weights.items()))
                best = score if best is None else max(best, score)
        checkpoints[str(minutes)] = {"completed_search_evaluations": count, "best_search_speedup": best}
    return checkpoints


def run_row(ident, root, config, audit_shape=None):
    row = {"id": ident, "status": "pending", "geomean_speedup": None}
    if not (root / "state.json").exists():
        if root.exists() and any(p.name != "controller.lock" for p in root.iterdir()):
            row.update(status="missing_evidence", error="Missing state.json in a nonempty run directory")
        return row
    try:
        state = read_json(root / "state.json")
        if (state["config_sha256"] != canonical_hash(config) or
                canonical_hash(read_json(root / "config.json")) != state["config_sha256"]):
            raise ValueError("Run configuration does not match its assigned live study arm")
        status = state["status"]
        row.update(status=status, stop_reason=state.get("stop_reason"))
        profiles = state.get("profiles", [])
        profile_seconds = sum(r.get("gpu_seconds", 0) for r in profiles)
        checks = state.get("checks", [])
        check_seconds = sum(r.get("gpu_seconds", 0) for r in checks)
        row["resources"] = {
            **state["used"], "search_active_seconds": state["search_active_seconds"],
            "search_queue_seconds": state["search_queue_seconds"],
            "post_search_active_seconds": state["active_seconds"] - state["search_active_seconds"],
            "total_active_seconds": state["active_seconds"], "wall_seconds": state["wall_seconds"],
            "queue_seconds": state["queue_seconds"],
            "gpu_lock_held_seconds": sum(r["gpu_seconds"] for r in state["evaluations"]) + profile_seconds + check_seconds,
            "profile_gpu_lock_held_seconds": profile_seconds,
            "profile_status_counts": dict(Counter(r.get("profile_status", r["status"]) for r in profiles)),
            "profile_csv_status_counts": dict(Counter(r.get("profile_csv_status", "unrecorded") for r in profiles)),
            "search_evaluations": sum(r["phase"] == "search" for r in state["evaluations"]),
            "final_evaluations": len(state["validation"]),
        }
        if config["evaluator"].get("quick_check"):
            row["resources"]["quick_check_gpu_lock_held_seconds"] = check_seconds
        if config["agent"].get("allow_subagents"):
            row["resources"]["token_usage_scope"] = "primary_thread"
        if config["agent"].get("native_goal"):
            recommendation = state.get("agent_recommendation")
            row["agent_recommendation"] = recommendation
            if recommendation is not None:
                eligible = next((r for r in state["evaluations"] if r["phase"] == "search" and r["all_pass"]
                                 and r["id"] == recommendation["evaluation_id"]), None)
                if (eligible is None or eligible.get("candidate_id") != recommendation["candidate_id"] or
                        not close(recommendation["log_score"], eligible["log_score"]) or
                        not eligible["search_active_seconds"] <= recommendation["search_active_seconds"] <=
                        config["limits"]["max_active_seconds"]):
                    raise ValueError("Agent recommendation disagrees with its search evaluation")
        if status == "complete":
            scores = complete_scores(root, config, state, audit_shape or audit_original_shape)
            row["exploratory_search_checkpoints_minutes"] = search_checkpoints(root, config, state, audit_shape)
            row.update(scores)
        elif status in {"no_valid_candidate", "validation_failed"}:
            candidate_failure(root, config, state)
            row["final_validation_statuses"] = [r["status"] for r in state["validation"]]
            problematic = [r for r in state["evaluations"] if r.get("status") in {"timeout", "error"}]
            if problematic:
                row["errors_for_review"] = [{"id": r["id"], "phase": r["phase"], "error": r.get("error")} for r in problematic]
            row["exploratory_search_checkpoints_minutes"] = search_checkpoints(root, config, state, audit_shape)
        elif status in {"failed", "interrupted", "needs_recovery", "validation_incomplete"}:
            row.update(status="infrastructure_or_incomplete", run_status=status, error=state.get("error"))
        elif status not in {"prepared", "running", "awaiting_validation", "validating"}:
            raise ValueError(f"Unrecognized run status {status!r}")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ArithmeticError) as exc:
        row.update(status="missing_evidence" if isinstance(exc, FileNotFoundError) else "invalid_evidence", error=str(exc))
    return row


def report(manifest_path):
    base = manifest_path.resolve().parent
    manifest = read_json(manifest_path)
    jobs = {entry["id"]: entry for entry in manifest["jobs"]}
    if len(manifest["jobs"]) != len(ORDER) or set(jobs) != set(ORDER):
        raise ValueError("Expected the six prespecified serial-r1..3 and shape-r1..3 jobs")
    first = read_json(base / jobs["shape-r1"]["config"])
    if first["agent"]["backend"] != "codex" or first["evaluator"]["kind"] != "command":
        raise ValueError("Synthetic or non-Codex runs cannot enter the pilot report")
    expected = assemble(base, first["evaluator"]["command"][0], first["agent"]["command"])
    if manifest != expected["manifest.json"]:
        raise ValueError("Batch order, worker count or job paths differ from the study plan")
    if read_json(base / "source-identity.json") != expected["source-identity.json"]:
        raise ValueError("Study source provenance differs from the frozen benchmark")
    rows = {}
    for ident in ORDER:
        job = jobs[ident]
        config = load_config(base / job["config"])
        config_path = f"configs/{ident}.json"
        prescribed = validate_config(expected[config_path], base / "configs")
        if canonical_hash(config) != canonical_hash(prescribed):
            raise ValueError(f"{ident}: expected the prespecified live study configuration")
        root = (base / job["run_dir"]).resolve()
        if root != (base / "runs" / ident).resolve():
            raise ValueError(f"{ident}: expected its own study run directory")
        rows[ident] = run_row(ident, root, config)
    pairs = []
    for index in (1, 2, 3):
        a, b = rows[f"serial-r{index}"], rows[f"shape-r{index}"]
        ratio = b["geomean_speedup"] / a["geomean_speedup"] if a["status"] == b["status"] == "complete" else None
        pairs.append({"repetition": index, "serial_status": a["status"], "shape_status": b["status"],
                      "shape_over_serial": ratio})
    ratios = [p["shape_over_serial"] for p in pairs if p["shape_over_serial"] is not None]
    return {"runs": list(rows.values()), "pairs": pairs, "complete_pairs": len(ratios),
            "paired_geometric_mean": math.exp(sum(map(math.log, ratios)) / 3) if len(ratios) == 3 else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("path", nargs="?", type=Path)
    paths.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    try:
        result = report(args.manifest or args.path or PREPARED / "manifest.json")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.exit(2, f"Could not verify study manifest: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
