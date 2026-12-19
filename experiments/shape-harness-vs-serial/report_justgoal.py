"""Audit and report paired A/B results separately for each JustGoal operator."""

import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from justgoal_workloads import TASK_IDS
from report import close, run_row
from prepare_gdn_six_hour import STUDY_ID, TASK as GDN_TASK, assemble as assemble_gdn_six_hour
from prepare_gpu_efficiency import assemble as assemble_gpu_efficiency
from prepare_justgoal import PREPARED, REFERENCE_FILE, REPETITIONS, SOURCE_IDENTITY, assemble
from prepare_managed_auth import assemble as assemble_managed_auth, uses_managed_auth
from shape_harness.config import load_config, validate_config
from shape_harness.storage import canonical_hash, read_json


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def audit_shape(shape, result, seeds, config):
    """Recompute one shape's latency from every captured workload in the frozen assignment."""
    task = config["task"]
    expected = task["workloads"][shape]
    workloads = result["workloads"]
    if result["all_pass"] is not True or not expected or set(workloads) != set(expected):
        raise ValueError(f"Missing or unexpected workload results for {shape}")

    references, candidates = [], []
    for uuid in expected:
        row = workloads[uuid]
        label = f"{shape}/{uuid}"
        checks = row["checks"]
        if (row["all_pass"] is not True or [check["seed"] for check in checks] != seeds or
                any(check["all_pass"] is not True or check["inputs_unchanged"] is not True for check in checks)):
            raise ValueError(f"Missing independent correctness checks for {label}")
        baseline = task["reference_workload_us"][uuid]
        reference = row["reference"]
        if (not positive(baseline) or reference["source"] != "frozen_qualification" or
                not close(reference["median_us"], baseline)):
            raise ValueError(f"Frozen reference latency differs for {label}")
        timing = row["candidate"]
        samples = timing["samples_us"]
        if len(samples) != 20 or not all(positive(sample) for sample in samples):
            raise ValueError(f"Expected 20 positive CUDA timing samples for {label}")
        latency = median(samples)
        if not close(timing["median_us"], latency) or not close(row["speedup"], baseline / latency):
            raise ValueError(f"Reported candidate latency or speedup differs for {label}")
        references.append(baseline)
        candidates.append(latency)

    reference = geometric_mean(references)
    candidate = geometric_mean(candidates)
    if (not close(task["reference_us"][shape], reference) or
            not close(result["reference"]["median_us"], reference) or
            not close(result["candidate"]["median_us"], candidate) or
            not close(result["speedup"], reference / candidate)):
        raise ValueError(f"Shape score disagrees with its workload geometric means for {shape}")
    return candidate


def task_pairs(task, config, rows):
    pairs = []
    for repetition in REPETITIONS:
        serial = rows[f"{task}-serial-r{repetition}"]
        shape = rows[f"{task}-shape-r{repetition}"]
        ratio = (shape["geomean_speedup"] / serial["geomean_speedup"]
                 if serial["status"] == shape["status"] == "complete" else None)
        pairs.append({"repetition": repetition, "serial_id": serial["id"], "shape_id": shape["id"],
                      "serial_status": serial["status"], "shape_status": shape["status"],
                      "shape_over_serial": ratio})
    ratios = [pair["shape_over_serial"] for pair in pairs if pair["shape_over_serial"] is not None]
    return {
        "shape_count": len(config["shape_ids"]),
        "workload_count": sum(map(len, config["workloads"].values())),
        "pairs": pairs,
        "complete_pairs": len(ratios),
        "paired_geometric_mean": geometric_mean(ratios) if len(ratios) == len(pairs) else None,
    }


def report(manifest_path):
    base = manifest_path.resolve().parent
    manifest = read_json(manifest_path)
    gdn_only = manifest.get("study") == STUDY_ID
    task_ids = (GDN_TASK,) if gdn_only else TASK_IDS
    first = read_json(base / "configs" / f"{task_ids[0]}-shape-r{REPETITIONS[0]}.json")
    if first["agent"]["backend"] != "codex" or first["evaluator"]["kind"] != "command":
        raise ValueError("The paired study requires Codex and the isolated command evaluator")
    if gdn_only:
        assemble_expected = assemble_gdn_six_hour
    elif first["evaluator"].get("prepare_before_gpu_lock"):
        assemble_expected = assemble_gpu_efficiency
    else:
        assemble_expected = assemble_managed_auth if uses_managed_auth(first["agent"]["command"]) else assemble
    expected = assemble_expected(base, first["evaluator"]["command"][0], first["agent"]["command"])
    if manifest != expected["manifest.json"]:
        raise ValueError("The manifest differs from the prespecified task pairs or their dispatch order")
    if read_json(base / SOURCE_IDENTITY) != expected[SOURCE_IDENTITY]:
        raise ValueError("Study source provenance differs from the frozen inputs and qualification references")
    if read_json(base / REFERENCE_FILE) != expected[REFERENCE_FILE]:
        raise ValueError("Runtime reference latencies differ from the frozen qualification results")

    rows, tasks = {}, {}
    for job in manifest["jobs"]:
        ident = job["id"]
        config = load_config(base / job["config"])
        prescribed = validate_config(expected[job["config"]], base / "configs")
        if canonical_hash(config) != canonical_hash(prescribed):
            raise ValueError(f"{ident}: expected the prespecified live study configuration")
        root = (base / job["run_dir"]).resolve()
        if root != (base / "runs" / ident).resolve():
            raise ValueError(f"{ident}: expected its own study run directory")
        task = config["task"]["id"]
        rows[ident] = {"task": task, **run_row(ident, root, config, audit_shape)}
        tasks[task] = config["task"]

    counts = {task: task_pairs(task, tasks[task], rows) for task in task_ids}
    return {"runs": list(rows.values()), "tasks": counts,
            "complete_pairs": sum(row["complete_pairs"] for row in counts.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=PREPARED / "manifest.json")
    args = parser.parse_args()
    try:
        result = report(args.manifest)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ArithmeticError) as error:
        parser.exit(2, f"Could not verify study manifest: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
