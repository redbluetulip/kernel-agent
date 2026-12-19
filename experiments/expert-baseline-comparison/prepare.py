"""Freeze eight FYP 3.1 jobs from the existing local qualification and launchers."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from diagnostic_runtime import stage


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WIN_MOUNT = PurePosixPath("/path/to/project")
PACKAGE = WIN_MOUNT / "experiments" / HERE.name
OLD = HERE.parent / "open-kernel-agents"
STUDY = HERE.parent / "shape-harness-vs-serial"
LAB = PurePosixPath("/path/to/runtime")
LIVE = LAB / "experiments" / HERE.name
RUN = "fyp31-6h"
PYTHON = str(LAB / "venv/bin/python")
SYS_PYTHON = "/usr/bin/python3"
MODEL, EFFORT, ACTIVE = "gpt-6.1-sol", "high", 21600
GPU_LOCK = str(LAB / "experiments/local-justgoal-fixed-eval-20261103/gpu.lock")
SEARCH, FINAL = [0, 1, 2], [101, 102, 103]
DSA, GDN, MOE = "dsa_decode_fwd", "gdn_fwd", "moe_fp8_fwd"
ORDER = (("atrex", DSA), ("kda", GDN), ("goal", DSA),
         ("atrex", GDN), ("kda", DSA), ("goal", MOE), ("kda", MOE), ("atrex", MOE))
LOCKED_KDA_UPDATES = ("launch.py", "workflow/driver.py", "evaluator_adapter.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wsl(path):
    return str(WIN_MOUNT / path.relative_to(REPO).as_posix())


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def goal_configuration(frozen, task, runtime, source_hashes):
    config = deepcopy(frozen)
    config["task"]["description"] = config["task"]["description"].replace("two effective hours", "six effective hours")
    config["limits"]["max_active_seconds"] = ACTIVE
    agent = config["agent"]
    agent.update(model=MODEL, effort=EFFORT)
    agent["native_goal"] = agent["native_goal"].replace("two-hour", "six-hour")
    agent["reactivate_goal_until_budget"] = True
    agent["command"][agent["command"].index("--min-remaining-seconds") + 1] = str(3 * ACTIVE + 900)
    agent["documentation"] = wsl(STUDY / "toolchain-reference.md")
    evaluator = config["evaluator"]
    evaluator["command"] = list(runtime["command"])
    evaluator["command"][1] = str(PACKAGE / "evaluator-runtime" / Path(runtime["command"][1]).name)
    evaluator["hold_gpu_through_profile_import"] = True
    evaluator["provenance_files"] = [
        str(PACKAGE / "evaluator-runtime" / name) for name in source_hashes
    ] + [wsl(STUDY / "prepared-justgoal-gpu-efficiency" / name)
         for name in ("reference-workload-us.json", "source-identity.json")]
    return config


def assemble(runtime_stage):
    pinned_atrex = read(OLD / "atrex/manifest.json")
    contract = read(OLD / "atrex/tasks/contract.json")
    atrex_runtime = pinned_atrex["experiment"]["trusted_evaluator_files_sha256"]
    trusted_kda = read(OLD / "kda/trusted-inputs.json")["formal_evaluator_sha256"]
    if {PurePosixPath(path).name: value for path, value in trusted_kda.items()} != atrex_runtime:
        raise ValueError("Atrex and KDA original evaluator hashes differ")
    source_hashes = stage(STUDY, runtime_stage, atrex_runtime)
    public = REPO / "Kernel_Trace/shared/public-baselines"
    original = STUDY / "prepared-justgoal-gpu-efficiency"
    original_reference = original / "reference-workload-us.json"
    if digest(original_reference) != contract["reference_sha256"]:
        raise ValueError("Search denominator changed")
    selection = read(public / "selection.json")
    release = {"active_seconds": ACTIVE, "model": MODEL, "effort": EFFORT, "experiment": {
        "trusted_evaluator_files_sha256": source_hashes,
        "trusted_evaluators": pinned_atrex["experiment"]["trusted_evaluators"],
    }, "kda_file_sha256": {name: digest(OLD / "kda" / name) for name in LOCKED_KDA_UPDATES},
        "search_feedback": {"reference_file": wsl(original_reference), "sha256": digest(original_reference)},
        "report_denominator": {"selection_file": wsl(public / "selection.json"),
                               "sha256": digest(public / "selection.json"),
                               "workload_csv_sha256": digest(public / "workloads.csv")},
        "correctness": contract["correctness"], "gpu_lock": GPU_LOCK,
        "tooling_sha256": {}}
    tools = [OLD / "launch_atrex_kda_batch.py"]
    tools.extend(path for path in (OLD / "atrex").glob("*.py") if not path.name.startswith("verify_"))
    tools.extend((REPO / "experiment-tools/shape_harness" / name) for name in
                 ("__main__.py", "codex_backend.py", "config.py", "controller.py", "bridge.py",
                  "evaluation.py", "feedback.py", "release_evaluator.py", "storage.py", "selection.py"))
    tools.extend(STUDY / name for name in
                 ("isolated_app_server_managed_auth.py", "isolated_app_server.py", "codex_auth_broker.py",
                  "toolchain-reference.md"))
    release["tooling_sha256"] = {wsl(path): digest(path) for path in tools}

    docs = {"release.json": release}
    jobs = []
    for framework, task in ORDER:
        atrex_task = read(OLD / "atrex/tasks" / task / "task.json")
        kda_task = read(OLD / "kda/task_inputs" / f"{task}.json")
        base = read(original / "configs" / f"{task}-serial-r1.json")
        frozen_goal = (read(STUDY / "prepared-justgoal-strict-cached/configs" / f"{task}-serial-r1.json")
                       if framework == "goal" else base)
        for field in ("workloads", "shape_ids", "weights", "inputs", "outputs", "reference_us",
                      "reference_workload_us"):
            if not atrex_task[field] == kda_task[field] == base["task"][field] == frozen_goal["task"][field]:
                raise ValueError(f"Task changed at {task}/{field}")
        kda = read(OLD / "kda/configs" / f"{task}.json")
        runtime = kda["evaluator"]
        if (runtime["global_gpu_lock"], runtime["search_seeds"], runtime["final_seeds"], kda["validation"]) != (
                GPU_LOCK, SEARCH, FINAL, {"repetitions": 3}):
            raise ValueError(f"Evaluator boundary changed for {task}")
        uuid_count = sum(map(len, kda_task["workloads"].values()))
        def membership(mapping):
            return {shape: set(uuids) for shape, uuids in mapping.items()}

        if membership(selection[task]["frozen_workloads"]) != membership(kda_task["workloads"]):
            raise ValueError(f"Public references use different workload UUIDs or shapes for {task}")
        run_dir = LIVE / framework / "runs" / task / RUN
        key = f"{framework}-{task}"
        config_path = f"configs/{key}.json"
        release_path = str(PACKAGE / "release.json")
        cwd = str(WIN_MOUNT / "experiment-tools")
        if framework == "atrex":
            cwd = wsl(OLD / "atrex")
            run_dir = LAB / "experiments/open-kernel-agents/atrex/runs" / task / RUN
            command = [PYTHON, "-B", f"{cwd}/launch.py", task, "--run-id", RUN, "--fyp-release", release_path]
            search, final = command + ["--launch", "--search-only"], command + ["--finalize"]
            rule = "native_canonical_promoted_incumbent"
            version = pinned_atrex["atrex"]["commit"]
        elif framework == "kda":
            cwd = str(LIVE / "kda")
            command = [SYS_PYTHON, "-B", f"{cwd}/launch.py"]
            args = ["--task", task, "--run-id", RUN, "--fyp-release", release_path, "--launch"]
            search, final = command + ["run", *args], command + ["validate", *args]
            rule = "highest_full_in_budget_log_score_then_earliest"
            version = "acdd79343c5e9d0c7cb96289f26fd3f1051ce785"
        else:
            goal_path = f"goal-configs/{task}.json"
            docs[goal_path] = goal_configuration(frozen_goal, task, runtime, source_hashes)
            command = [SYS_PYTHON, "-B", "-m", "shape_harness", "run",
                       "--config", str(PACKAGE / goal_path), "--run-dir", str(run_dir)]
            search, final = command + ["--execute", "--phase", "search"], command + [
                "--execute", "--phase", "finalize", "--resume"]
            rule = "highest_admitted_full_search_score"
            version = "Codex 0.163.0; Shape Harness files pinned in release.json"
        docs[config_path] = {"framework": framework, "task": task, "run_id": RUN,
                             "cwd": cwd, "run_dir": str(run_dir), "model": MODEL, "effort": EFFORT,
                             "active_seconds": ACTIVE, "gpu_lock": GPU_LOCK, "shape_count": len(kda_task["shape_ids"]),
                             "workload_count": uuid_count, "workload_map_sha256": contract["tasks"][task]["shape_workload_uuid_sha256"],
                             "search_seeds": SEARCH, "final_seeds": FINAL, "final_repetitions": 3,
                             "starts_from_empty_implementation": True,
                             "frozen_qualification_reference": release["search_feedback"],
                             "report_public_reference": "pending" if task == MOE else release["report_denominator"],
                             "evaluator": str(PACKAGE / "evaluator-runtime" / Path(runtime["command"][1]).name),
                             "oracle": "frozen_justgoal", "candidate_selection": rule, "version": version,
                             **({"atrex_mode": "leaderboard", "fast_episodes": 0} if framework == "atrex" else {}),
                             "search_command": search, "final_command": final}
        jobs.append({"framework": framework, "task": task, "config": config_path})
    docs["manifest.json"] = {"study": HERE.name, "max_active_searches": 3, "final_workers": 1,
                             "jobs": jobs, "release": "release.json",
                             "historical_result": "Kernel_Trace/20261128-gdn-codex-goal-6h"}
    return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        runtime = Path(temporary)
        docs = assemble(runtime)
        files = {name: encode(value) for name, value in docs.items()}
        files.update({f"evaluator-runtime/{path.name}": path.read_bytes() for path in runtime.iterdir()})
        for name, data in files.items():
            path = HERE / name
            if args.check:
                if path.read_bytes() != data:
                    raise ValueError(f"Prepared file differs: {name}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    print(f"{'Verified' if args.check else 'Prepared'} {len(docs['manifest.json']['jobs'])} searches")


if __name__ == "__main__":
    main()
