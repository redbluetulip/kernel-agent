"""Rebuild or verify the KDA copy of the frozen JustGoal task contract."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys


PROJECT = Path(__file__).resolve().parent
WSL_PROJECT = Path("/path/to/runtime/experiments/open-kernel-agents/kda")
REPOSITORY = PROJECT.parents[2] if os.name == "nt" else Path("/path/to/project")
AB_BATCH = REPOSITORY / "experiments" / "shape-harness-vs-serial"
FROZEN_BATCH = AB_BATCH / "prepared-justgoal-gpu-efficiency"
QUALIFICATION_ROOT = REPOSITORY / "experiments" / "justgoal-shape-qualification"
BASE_ENV = Path("/path/to/runtime")
GPU_LOCK = BASE_ENV / "experiments" / "local-justgoal-fixed-eval-20261103" / "gpu.lock"
TRANSPORT = REPOSITORY / "experiment-tools" / "shape_harness"
SMOKE_SHAPES = {
    "dsa_decode_fwd": "t1_p8462",
    "gdn_fwd": "t6_n1",
    "moe_fp8_fwd": "t1",
}
TRUSTED_SCORING_FILES = {
    AB_BATCH / filename for filename in (
        "candidate_worker.py", "isolated_evaluator.py", "justgoal_evaluator.py",
        "justgoal_evaluator_prepared.py", "justgoal_worker.py", "justgoal_worker_prepared.py",
        "justgoal_workloads.py",
    )
} | {QUALIFICATION_ROOT / "moe.py"}


def sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode_json(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def wsl_path(path):
    if os.name == "nt":
        return "/path/to/project/" + path.relative_to(REPOSITORY).as_posix()
    return path.as_posix()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _verify_task(config, selection, reference):
    task = config["task"]
    public = selection.public_task()
    public["workloads"] = public.pop("workload_uuids")
    for key, value in public.items():
        require(task[key] == value if key != "description" else task[key].startswith(value),
                f"Frozen task contract differs: {selection.task_id}/{key}")
    require(task["reference_workload_us"] == reference and set(reference) == set(selection.by_uuid),
            f"Frozen reference table differs: {selection.task_id}")
    require(task["reference_us"] == {
        shape: statistics.geometric_mean(reference[uuid] for uuid in uuids)
        for shape, uuids in task["workloads"].items()
    }, f"Frozen per-shape reference differs: {selection.task_id}")
    require(task["weights"] == {shape: 1 / len(task["shape_ids"]) for shape in task["shape_ids"]},
            f"Frozen shape weights differ: {selection.task_id}")
    require(config["initial_candidates"] == [] and
            config["initialization"] == {"from_scratch": True, "generated_candidates": 0},
            f"Unexpected initialization: {selection.task_id}")
    if selection.task_id == "moe_fp8_fwd":
        require(max(row["axes"]["seq_len"] for row in selection.rows) == 901
                and all(row["axes"]["seq_len"] > 901 for row in selection.provenance["excluded_workloads"]),
                "MoE workload boundary differs")


def documents():
    # Import the purpose-built frozen task loader without writing into the previous experiment.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(AB_BATCH))
    from justgoal_cached_routes import strict_evaluator_args, strict_runtime_files
    from justgoal_workloads import TASK_IDS, load_selection

    reference_path = FROZEN_BATCH / "reference-workload-us.json"
    source_identity_path = FROZEN_BATCH / "source-identity.json"
    manifest_path = FROZEN_BATCH / "manifest.json"
    source_identity = read_json(source_identity_path)
    references = read_json(reference_path)
    require(sha256(reference_path) == source_identity["reference_sha256"], "Frozen reference table changed")
    deployment = {}
    for path in sorted(TRUSTED_SCORING_FILES):
        relative = path.relative_to(REPOSITORY / "experiments").as_posix()
        digest = sha256(path)
        require(digest == source_identity["deployment_files_sha256"][relative],
                f"Trusted evaluator differs from the frozen source identity: {path}")
        deployment[wsl_path(path)] = digest
    strict_deployment = {wsl_path(AB_BATCH / name): sha256(AB_BATCH / name)
                         for name in strict_runtime_files()}
    jobs = {item["id"]: item["config"] for item in read_json(manifest_path)["jobs"]}
    files = {
        "trusted-inputs.json": {
            "frozen_batch": wsl_path(manifest_path),
            "source_identity": wsl_path(source_identity_path),
            "reference_times": wsl_path(reference_path),
            "qualification_root": wsl_path(QUALIFICATION_ROOT),
            "formal_evaluator_sha256": strict_deployment,
            "sha256": {
                wsl_path(manifest_path): sha256(manifest_path),
                wsl_path(source_identity_path): sha256(source_identity_path),
                wsl_path(reference_path): sha256(reference_path),
                wsl_path(QUALIFICATION_ROOT / "shape-sets.json"): sha256(QUALIFICATION_ROOT / "shape-sets.json"),
                **deployment,
                **strict_deployment,
                wsl_path(AB_BATCH / "acceptance_justgoal.py"): sha256(AB_BATCH / "acceptance_justgoal.py"),
                **{wsl_path(TRANSPORT / name): sha256(TRANSPORT / name)
                   for name in ("__init__.py", "evaluation.py", "feedback.py", "storage.py")},
            },
            "timing": source_identity["timing"],
            "tasks": {},
        },
    }
    summary = []
    for task_id in TASK_IDS:
        original_config = FROZEN_BATCH / jobs[task_id + "-serial-r1"]
        config = read_json(original_config)
        selection = load_selection(task_id, verify_assets=True)
        require(selection.provenance == source_identity["tasks"][task_id], f"Source identity changed: {task_id}")
        _verify_task(config, selection, references[task_id])
        task = config["task"]
        public_file = f"task_inputs/{task_id}.json"
        files[public_file] = task
        evidence = {
            "serial_config": wsl_path(original_config),
            "serial_config_sha256": sha256(original_config),
            "shape_count": len(task["shape_ids"]),
            "workload_count": task["workload_count"],
            "task_file": public_file,
            "task_file_sha256": hashlib.sha256(encode_json(task)).hexdigest(),
            "workload_uuids_in_dataset_order": selection.provenance["workload_uuids"],
            "reference_mode": selection.reference_mode,
            "excluded_workloads": selection.provenance["excluded_workloads"],
        }
        files["trusted-inputs.json"]["tasks"][task_id] = evidence
        files["trusted-inputs.json"]["sha256"][wsl_path(original_config)] = evidence["serial_config_sha256"]
        evaluator = config["evaluator"].copy()
        evaluator.pop("provenance_files")
        evaluator["command"] = list(evaluator["command"])
        evaluator["command"][1] = wsl_path(AB_BATCH / "justgoal_evaluator_prepared.py")
        evaluator["command"][evaluator["command"].index("--reference-file") + 1] = wsl_path(reference_path)
        evaluator["command"].extend(["--qualification-root", wsl_path(QUALIFICATION_ROOT)])
        smoke_evaluator_command = list(evaluator["command"])
        script, cached_args = strict_evaluator_args(task_id, "{phase}")
        evaluator["command"][1] = wsl_path(AB_BATCH / script)
        evaluator["command"].extend(cached_args)
        require(evaluator["command"][1] in strict_deployment, f"Unpinned formal evaluator for {task_id}")
        evidence["formal_evaluator"] = evaluator["command"][1]
        evidence["smoke_evaluator"] = smoke_evaluator_command[1]
        require(
            evaluator["global_gpu_lock"] == GPU_LOCK.as_posix()
            and evaluator["search_seeds"] == [0, 1, 2]
            and evaluator["final_seeds"] == [101, 102, 103]
            and config["validation"]["repetitions"] == 3
            and config["limits"] == {"mode": "time_only", "max_active_seconds": 7200}
            and (config["agent"]["model"], config["agent"]["effort"]) == ("gpt-6-astra", "medium"),
            f"Unexpected scoring protocol for {task_id}",
        )
        shape = SMOKE_SHAPES[task_id]
        workloads = task["workloads"][shape]
        require(len(workloads) == 1, f"Smoke may contain only one workload for {task_id}")
        smoke = {"shape": shape, "uuid": workloads[0], "search_seeds": [0],
                 "timing_samples": 20, "active_timeout_seconds": 180, "queue_timeout_seconds": 60}
        config_file = f"configs/{task_id}.json"
        files[config_file] = {
            "task_input": public_file,
            "task_input_sha256": evidence["task_file_sha256"],
            "initial_candidates": config["initial_candidates"],
            "initialization": config["initialization"],
            "limits": config["limits"],
            "model": config["agent"]["model"],
            "effort": config["agent"]["effort"],
            "validation": config["validation"],
            "evaluator": evaluator,
            "smoke_evaluator_command": smoke_evaluator_command,
            "smoke": smoke,
        }
        evidence["config_file"] = config_file
        evidence["config_file_sha256"] = hashlib.sha256(encode_json(files[config_file])).hexdigest()
        summary.append({"task": task_id, "shapes": evidence["shape_count"], "workloads": evidence["workload_count"],
                        "captures_verified": len(selection.assets), "smoke": smoke})
    files["smoke/gpu-plan.json"] = {
        "fixture": "Trusted original reference fixture, including the original per-expert FP32 MoE adaptation",
        "global_gpu_lock": GPU_LOCK.as_posix(),
        "evidence": "smoke/gpu/<task>/attempt-N",
        "tasks": {row["task"]: row["smoke"] for row in summary},
        "optional_profile": {"task": "gdn_fwd", "shape": SMOKE_SHAPES["gdn_fwd"], "launch_cap": 8},
    }
    return files, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the project-local task contract")
    args = parser.parse_args()
    files, summary = documents()
    for relative, value in files.items():
        path = PROJECT / relative
        expected = encode_json(value)
        if args.write and (not path.is_file() or path.read_bytes() != expected):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(expected)
        else:
            require(path.read_bytes() == expected, f"Prepared contract differs: {path}")
    print(encode_json({"input_contract": "verified", "tasks": summary}).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
