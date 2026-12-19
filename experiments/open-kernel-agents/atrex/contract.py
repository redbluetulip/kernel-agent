"""Verify the frozen JustGoal task inputs and prepare public Atrex task files."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import statistics


PROJECT = Path(__file__).resolve().parent
DEFAULT_EXPERIMENTS = PROJECT.parent.parent
if not (DEFAULT_EXPERIMENTS / "shape-harness-vs-serial").is_dir():
    DEFAULT_EXPERIMENTS = Path("/path/to/project/experiments")

STUDY_NAME = "shape-harness-vs-serial"
QUALIFICATION_NAME = "justgoal-shape-qualification"
PREPARED_NAME = "prepared-justgoal-gpu-efficiency"
SOURCE_IDENTITY_SHA = "7a1e4a9b489d5e69acf6bd9ecc92a6b6694458b50b96c5265187212e8580076c"
SOURCE_MANIFEST_SHA = "db4cc2a732c70d7d73129afc95aa1033b1de701c6f0451b3cca2524b49f63dd8"
CONFIG_HASHES = {
    "dsa_decode_fwd": "2a3c9b4ed6c385dc2fb2a494f846bfb6c5a48410ad462fb4a10220a4d950e366",
    "gdn_fwd": "c45b3277b8d577ecccb8cac88d855b34093828fb8c7db242780cc58c2748b3cb",
    "moe_fp8_fwd": "335f114ceeaf74b6dff592b000508d8c11954d8d07c5a30964f32d76eb3fc10a",
}
TASK_IDS = tuple(CONFIG_HASHES)
SMOKE_CASES = {
    "dsa_decode_fwd": ("t1_p8462", "0c23b10c7b7645719517828c12eaa1d2"),
    "gdn_fwd": ("t6_n1", "77daf91d-0660-4c4b-8c32-336a69281cd9"),
    "moe_fp8_fwd": ("t1", "e05c6c03-5603-4a1c-b34c-dcce0ecaeea4"),
}
MODEL = "gpt-6-astra"
EFFORT = "medium"
BUDGET = {"mode": "time_only", "max_active_seconds": 7200}
GPU_LOCK = "/path/to/runtime/experiments/local-justgoal-fixed-eval-20261103/gpu.lock"
SEARCH_SEEDS = [0, 1, 2]
FINAL_SEEDS = [101, 102, 103]
FINAL_REPETITIONS = 3


def pinned_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen file differs: {path}")
    return data


def _json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _replace(text, original, adapted):
    if text.count(original) != 1:
        raise ValueError(f"The frozen task prompt changed around {original!r}")
    return text.replace(original, adapted)


def _public_task(task):
    description = task["description"]
    edits = (
        ("Implement candidate/candidate.py with", "Implement kernel.py with"),
        (
            "Submit each version you want considered with python evaluate.py.",
            "Submit each version you want considered with atrex-evaluate.",
        ),
        (
            "Use python evaluate.py profile --shape SHAPE_ID for optional NCU diagnostics on a listed shape. "
            "See toolchain.md for runtime and API notes. Use the provided evaluate.py tool for all GPU feedback.",
            "Use atrex-evaluate profile --shape SHAPE_ID for optional NCU diagnostics on a listed shape. "
            "Use these commands for all GPU feedback.",
        ),
    )
    for original, adapted in edits:
        description = _replace(description, original, adapted)
    return {**task, "description": description}


def _verified_task(config, selection, references, identity):
    task = config["task"]
    task_id = selection.task_id
    expected_public = selection.public_task()
    for key, value in expected_public.items():
        actual = task["workloads"] if key == "workload_uuids" else task[key]
        if key != "description" and actual != value:
            raise ValueError(f"Frozen task field differs for {task_id}: {key}")
    if set(references) != set(selection.by_uuid) or task["reference_workload_us"] != references:
        raise ValueError(f"Frozen reference UUIDs or values differ for {task_id}")
    if selection.provenance != identity:
        raise ValueError(f"Qualification identity differs for {task_id}")
    if task["weights"] != dict.fromkeys(selection.shape_ids, 1 / len(selection.shape_ids)):
        raise ValueError(f"Shape weights differ for {task_id}")
    if set(task["reference_us"]) != set(selection.shape_ids):
        raise ValueError(f"Frozen shape reference coverage differs for {task_id}")
    for shape, uuids in task["workloads"].items():
        reference = statistics.geometric_mean(references[uuid] for uuid in uuids)
        if not math.isclose(reference, task["reference_us"][shape], rel_tol=1e-12):
            raise ValueError(f"Frozen per-shape references differ for {task_id}/{shape}")
    if task_id == "moe_fp8_fwd":
        if max(group["axes"]["seq_len"] for group in selection.groups.values()) != 901:
            raise ValueError("MoE qualification no longer ends at seq_len 901")
        if any(item["axes"]["seq_len"] <= 901 for item in identity["excluded_workloads"]):
            raise ValueError("MoE qualification excluded a workload in scope")
    if config["initial_candidates"] or config["initialization"] != {
        "from_scratch": True, "generated_candidates": 0,
    }:
        raise ValueError(f"Initialization differs for {task_id}")
    if config["limits"] != BUDGET or config["validation"] != {"repetitions": FINAL_REPETITIONS}:
        raise ValueError(f"Budget or validation repetitions differ for {task_id}")
    agent = config["agent"]
    if (agent["backend"], agent["model"], agent["effort"]) != ("codex", MODEL, EFFORT):
        raise ValueError(f"Codex model or effort differs for {task_id}")
    evaluator = config["evaluator"]
    if (evaluator["global_gpu_lock"], evaluator["budget_mode"], evaluator["search_seeds"],
        evaluator["final_seeds"]) != (GPU_LOCK, BUDGET["mode"], SEARCH_SEEDS, FINAL_SEEDS):
        raise ValueError(f"Evaluator lock or seeds differ for {task_id}")
    if not evaluator["prepare_before_gpu_lock"] or not evaluator["diagnostics"] or not evaluator["quick_check"]:
        raise ValueError(f"Prepared evaluator flags differ for {task_id}")
    shape, uuid = SMOKE_CASES[task_id]
    if task["workloads"][shape] != [uuid]:
        raise ValueError(f"Smoke workload is outside its frozen singleton shape: {task_id}/{uuid}")
    return _public_task(task)


def load_contract(experiments=DEFAULT_EXPERIMENTS, *, verify_assets=False):
    """Read the original task contract without importing Torch, calling GPU or launching a model."""
    experiments = Path(experiments)
    study = experiments / STUDY_NAME
    prepared = study / PREPARED_NAME
    qualification = experiments / QUALIFICATION_NAME
    original_jobs = json.loads(pinned_bytes(prepared / "manifest.json", SOURCE_MANIFEST_SHA))["jobs"]
    identity = json.loads(pinned_bytes(prepared / "source-identity.json", SOURCE_IDENTITY_SHA))
    reference_file = prepared / identity["reference_file"]
    frozen = json.loads(pinned_bytes(reference_file, identity["reference_sha256"]))
    for path, digest in identity["deployment_files_sha256"].items():
        pinned_bytes(experiments / path, digest)
    load_selection = runpy.run_path(str(study / "justgoal_workloads.py"))["load_selection"]
    sources = {}
    public_tasks = {}
    for task_id, config_sha in CONFIG_HASHES.items():
        job_id = f"{task_id}-serial-r1"
        job = next(job for job in original_jobs if job["id"] == job_id)
        config_path = prepared / job["config"]
        config = json.loads(pinned_bytes(config_path, config_sha))
        selection = load_selection(task_id, qualification_root=qualification, verify_assets=verify_assets)
        task = _verified_task(config, selection, frozen[task_id], identity["tasks"][task_id])
        public_tasks[task_id] = task
        smoke_shape, smoke_uuid = SMOKE_CASES[task_id]
        evaluator = config["evaluator"]
        evaluator_path = (config_path.parent / evaluator["command"][1]).resolve()
        sources[task_id] = {
            "public_task": f"tasks/{task_id}/task.json",
            "public_prompt": f"tasks/{task_id}/TASK.md",
            "shape_count": len(task["shape_ids"]),
            "workload_count": task["workload_count"],
            "shape_workload_uuid_sha256": hashlib.sha256(_json(task["workloads"]).encode("utf-8")).hexdigest(),
            "config": config_path.relative_to(experiments).as_posix(),
            "config_sha256": config_sha,
            "definition": identity["tasks"][task_id]["definition"],
            "reference_mode": selection.reference_mode,
            "initialization": {**config["initialization"], "initial_candidates": []},
            "evaluator": {
                "python": evaluator["command"][0],
                "file": evaluator_path.relative_to(experiments.resolve()).as_posix(),
                "sha256": identity["deployment_files_sha256"][
                    evaluator_path.relative_to(experiments.resolve()).as_posix()
                ],
                "prepare_before_gpu_lock": True,
                "quick_check": True,
                "profile": evaluator["profile"],
            },
            "excluded_workloads": selection.provenance["excluded_workloads"],
            "smoke_case": {"shape": smoke_shape, "uuid": smoke_uuid},
        }
    return ({
        "schema_version": 1,
        "source_root": "experiments",
        "prepared_manifest": (prepared / "manifest.json").relative_to(experiments).as_posix(),
        "prepared_manifest_sha256": SOURCE_MANIFEST_SHA,
        "source_identity": (prepared / "source-identity.json").relative_to(experiments).as_posix(),
        "source_identity_sha256": SOURCE_IDENTITY_SHA,
        "qualification_sets": (qualification / "shape-sets.json").relative_to(experiments).as_posix(),
        "qualification_sets_sha256": next(iter(identity["tasks"].values()))["metadata_sha256"]["shape-sets.json"],
        "reference_file": reference_file.relative_to(experiments).as_posix(),
        "reference_sha256": identity["reference_sha256"],
        "timing": identity["timing"],
        "correctness": {"bfloat16": {"atol": 0.01, "rtol": 0.02},
                        "float32": {"atol": 0.0002, "rtol": 0.002}},
        "model": MODEL,
        "effort": EFFORT,
        "budget": BUDGET,
        "global_gpu_lock": GPU_LOCK,
        "search_seeds": SEARCH_SEEDS,
        "final_seeds": FINAL_SEEDS,
        "final_repetitions": FINAL_REPETITIONS,
        "tasks": sources,
    }, public_tasks)


def _task_prompt(task):
    return (
        f"# {task['id']}\n\n"
        f"{task['description']}\n\n"
        "Read `task.json` for the complete named input and output signature, assigned shapes, "
        "workload UUIDs, equal shape weights and frozen latency per workload. Start with an empty "
        "candidate workspace. Only use the workspace and tools provided for the task.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--verify-assets", action="store_true", help="Hash every captured workload tensor file")
    parser.add_argument("--write", action="store_true", help="Materialize the verified public tasks in this project")
    args = parser.parse_args()
    contract, tasks = load_contract(args.experiments, verify_assets=args.verify_assets)
    files = {PROJECT / "tasks/contract.json": _json(contract)}
    for task_id, task in tasks.items():
        folder = PROJECT / "tasks" / task_id
        files[folder / "task.json"] = _json(task)
        files[folder / "TASK.md"] = _task_prompt(task)
    for path, value in files.items():
        data = value.encode("utf-8")
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"Staged Atrex task differs: {path}")
    print(_json({
        "status": "passed",
        "verification": "frozen source and staged public contracts",
        "verified_asset_hashes": args.verify_assets,
        "source_identity_sha256": SOURCE_IDENTITY_SHA,
        "reference_sha256": contract["reference_sha256"],
        "tasks": {
            task_id: {
                key: info[key] for key in (
                    "shape_count", "workload_count", "shape_workload_uuid_sha256", "smoke_case",
                )
            } for task_id, info in contract["tasks"].items()
        },
    }), end="")


if __name__ == "__main__":
    main()
