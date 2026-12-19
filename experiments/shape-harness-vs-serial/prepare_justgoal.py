"""Assemble or verify the paired JustGoal A/B study without executing its runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from statistics import geometric_mean
import tempfile

from justgoal_workloads import QUALIFICATION_ROOT, TASK_IDS, load_selection
from prepare import DOCUMENTATION, HISTORY_DEPLOYMENT, ISOLATION, LINUX_ROOT, NCU, STUDY
from prepare import launcher_path, path_from, read, sha256


PREPARED = STUDY / "prepared-justgoal"
REFERENCE_FILE = "reference-workload-us.json"
SOURCE_IDENTITY = "source-identity.json"
REPETITIONS = (1,)
RUN_ORDER = tuple(f"{arm}-r{rep}" for rep in REPETITIONS for arm in ("serial", "shape"))
COMMON_GOAL = (
    "Implement candidate/candidate.py with run(**named_inputs) for RTX 4060 Laptop, sm_89, 8 GiB. "
    "Return all specified outputs with exact shapes, dtypes and device and preserve all inputs. "
    "Use Triton or custom CUDA for the main computation. PyTorch allocation and host launch setup "
    "are allowed. Implement the main computation yourself. BF16 atol=0.01, rtol=0.02; "
    "FP32 atol=0.0002, rtol=0.002. Every workload UUID in every listed shape must pass. "
    "The evaluator times each candidate workload using the median of 20 cold-cache CUDA event "
    "samples and uses frozen per-workload qualification reference times. It takes a geometric mean "
    "over the workloads within each shape, then weights the shape speedups equally in the task score. "
    "Optimize that score. A reference target is a geometric mean of at least 1.2 with each shape at "
    "least 1.0. The search has two effective hours, excluding GPU lock queue time. You may choose "
    "your implementation, workflow and internal shape dispatch. Save and evaluate promising complete "
    "versions during each turn and keep improving after reaching a performance milestone. Submit each "
    "version you want considered with python evaluate.py. Only successful full-workload evaluations "
    "completed before the search deadline qualify for selection. Use python evaluate.py profile "
    "--shape SHAPE_ID for optional NCU diagnostics on a listed shape. See toolchain.md for runtime "
    "and API notes. Use the provided evaluate.py tool for all GPU feedback. Do not access the GPU "
    "directly, read reference/baseline source, or use external solutions."
)
NATIVE_GOAL = (
    "Keep improving the complete operator implementation for every assigned shape and workload "
    "under the two-hour effective search budget. Use the shared correctness and performance "
    "requirements. Save and evaluate promising implementations during the run. Reaching the "
    "reference performance target is a milestone. Use the remaining search budget to keep improving. "
    "You may nominate a measured valid implementation for the final record with python evaluate.py "
    "recommend CANDIDATE_ID."
)


def _document(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _runtime_path(path):
    path = path.resolve()
    if os.name == "nt":
        return str(PurePosixPath("/mnt") / path.drive[0].lower() / path.relative_to(path.anchor).as_posix())
    return str(path)


def _reference_times(selection):
    values = {}
    for path in selection.source_paths:
        if path.parent.parent.name != "results":
            continue
        data = path.read_bytes()
        relative = path.relative_to(QUALIFICATION_ROOT).as_posix()
        if hashlib.sha256(data).hexdigest() != selection.provenance["metadata_sha256"][relative]:
            raise ValueError(f"Qualification record changed while preparing: {path}")
        result = json.loads(data)
        values[result["uuid"]] = result["timing"]["median_us"]
    expected = [row["uuid"] for row in selection.rows]
    if set(values) != set(expected):
        raise ValueError(f"Frozen reference timings do not cover {selection.task_id}")
    return {uuid: values[uuid] for uuid in expected}


def assemble(output, evaluator_python, agent_command):
    output = Path(output).resolve()
    configs = output / "configs"
    deployment = (
        STUDY / "prepare_justgoal.py", STUDY / "prepare.py", STUDY / "justgoal_workloads.py",
        STUDY / "justgoal_evaluator.py", STUDY / "justgoal_worker.py", STUDY / "isolated_evaluator.py",
        STUDY / "candidate_worker.py", STUDY / "isolated_app_server.py", DOCUMENTATION,
        ISOLATION / "sandbox.py", ISOLATION / "runtime-env.json",
        QUALIFICATION_ROOT / "dsa.py", QUALIFICATION_ROOT / "moe.py",
    )
    selections = {name: load_selection(name, verify_assets=True) for name in TASK_IDS}
    references = {name: _reference_times(selection) for name, selection in selections.items()}
    identity = {
        "tasks": {name: selection.provenance for name, selection in selections.items()},
        "deployment_files_sha256": {path_from(STUDY.parent, path): sha256(path) for path in deployment},
        "reference_file": REFERENCE_FILE,
        "reference_sha256": hashlib.sha256(_document(references).encode("utf-8")).hexdigest(),
        "timing": {
            "reference": "Frozen median from local qualification for each original workload UUID.",
            "candidate": "Median of 20 cold-cache CUDA event samples for each original workload UUID.",
            "within_shape": "Equal-weight geometric mean over the shape's workload UUIDs.",
            "within_task": "Equal-weight geometric mean of shape speedups.",
        },
    }
    common_agent = {
        "backend": "codex", "model": "gpt-6-astra", "effort": "medium",
        "restrict_read_access": True,
        "readable_roots": read(ISOLATION / "runtime-env.json")["read_only_runtime_paths"],
        "command": agent_command,
        "documentation": path_from(configs, DOCUMENTATION),
    }
    documents = {SOURCE_IDENTITY: identity, REFERENCE_FILE: references}
    jobs = []
    for task_id, selection in selections.items():
        task = selection.public_task()
        workloads = task.pop("workload_uuids")
        task_references = references[task_id]
        task.update(
            description=task["description"] + " " + COMMON_GOAL,
            workloads=workloads,
            reference_workload_us=task_references,
            reference_us={shape: geometric_mean(task_references[uuid] for uuid in uuids)
                          for shape, uuids in workloads.items()},
            weights={shape: 1 / len(workloads) for shape in workloads},
        )
        sources = [path for path in selection.source_paths if path.parent.parent.name != "results"]
        common_evaluator = {
            "kind": "command",
            "command": [
                evaluator_python, path_from(configs, STUDY / "justgoal_evaluator.py"), "--mode", "evaluate",
                "--task", task_id, "--candidate", "{candidate}", "--shapes", "{shapes}",
                "--seeds", "{seeds}", "--output", "{output}",
                "--reference-file", _runtime_path(output / REFERENCE_FILE),
            ],
            "global_gpu_lock": str(HISTORY_DEPLOYMENT / "gpu.lock"),
            "budget_mode": "time_only",
            "search_seeds": [0, 1, 2], "final_seeds": [101, 102, 103],
            "diagnostics": True,
            "profile": {"ncu": NCU, "launch_cap": 8, "capture": "evaluator"},
            "provenance_files": [path_from(configs, path) for path in (*deployment, *sources)]
                                + [f"../{SOURCE_IDENTITY}", f"../{REFERENCE_FILE}"],
        }
        for suffix in RUN_ORDER:
            arm, repetition = suffix.split("-r")
            run_id = f"{task_id}-{suffix}"
            filename = f"configs/{run_id}.json"
            agent = common_agent
            if arm == "serial":
                agent = {**common_agent, "native_goal": NATIVE_GOAL, "command": [*agent_command, "--enable-goals"]}
            documents[filename] = {
                "version": 1, "task": task, "initial_candidates": [],
                "initialization": {"from_scratch": True, "generated_candidates": 0},
                "search": {"workflow": "single_session" if arm == "serial" else "parent_search",
                           "auto_evaluate_submission": False, "implementation_only_bundle": True,
                           "policy": "shape_softmax", "capacity": 8, "temperature": 0.25,
                           "epsilon": 0.1, "seed": 1100 + int(repetition)},
                "limits": {"mode": "time_only", "max_active_seconds": 7200},
                "validation": {"repetitions": 3}, "agent": agent, "evaluator": common_evaluator,
            }
            jobs.append({"id": run_id, "config": filename, "run_dir": f"runs/{run_id}"})
    documents["manifest.json"] = {"workers": 3, "jobs": jobs}
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--evaluator-python", default=LINUX_ROOT + "/venv/bin/python")
    parser.add_argument("--agent-command-json", help="Deployment's complete app-server wrapper argv as a JSON array")
    parser.add_argument("--check", action="store_true", help="Verify an existing plan and every selected capture")
    args = parser.parse_args()
    command = json.loads(args.agent_command_json) if args.agent_command_json else ["/usr/bin/python3", launcher_path()]
    if not isinstance(command, list) or not command or not all(isinstance(item, str) and item for item in command):
        parser.error("Agent command must be a nonempty JSON array of nonempty strings")
    output = args.output.resolve()
    if not args.check and output.exists():
        parser.error(f"Output already exists: {output}. Use --check or select a new directory.")
    documents = assemble(output, args.evaluator_python, command)
    if args.check:
        for relative, expected in documents.items():
            if (output / relative).read_bytes() != _document(expected).encode("utf-8"):
                raise ValueError(f"Prepared study document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as staging:
            stage = Path(staging) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, document in documents.items():
                (stage / relative).write_bytes(_document(document).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} {len(documents['manifest.json']['jobs'])} paired runs: "
          f"{output / 'manifest.json'}")


if __name__ == "__main__":
    main()
