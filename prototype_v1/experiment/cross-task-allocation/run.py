"""Prepare, inspect and explicitly launch the frozen experiment stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

BATCH = Path(__file__).resolve().parent
PROTOTYPE = BATCH.parents[1]
STUDY = PROTOTYPE.parent / "experiments/shape-harness-vs-serial"
DEFAULT_RUNTIME = Path("/path/to/runtime/experiments") / BATCH.name / "attempt-03"
DEFAULT_EVAL_PYTHON = Path("/path/to/runtime/venv/bin/python")
CUDA_OVERRIDES = ("CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
                  "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")
sys.path.insert(0, str(PROTOTYPE))
sys.path.insert(0, str(STUDY))

from gdn import live_config
from justgoal_cached_routes import strict_evaluator_args, strict_runtime_files
from learning_store import LearningStore
from planner import configure_planner
from standalone import validate
from shape_harness.storage import RunLock, atomic_json, canonical_hash, read_json


SETTINGS = read_json(BATCH / "settings.json")
HOLDOUT_MODES = {"v1": "experience", "v2": "prompt"}
LEARNING_STAGES = {f"learn-{label}": mode for label, mode in HOLDOUT_MODES.items()}
STAGES = ("baseline", *LEARNING_STAGES, "holdout", "holdout-v1", "holdout-v2")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def use_frozen_gpu_environment():
    """Match the shared cache's device selection and math environment."""
    for name in CUDA_OVERRIDES:
        os.environ.pop(name, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def base_config(task_id, args):
    spec = SETTINGS["tasks"][task_id]
    path = STUDY / spec["source"]
    frozen = read_json(path)
    task = frozen["task"]
    if (task["id"] != task_id or len(task["shape_ids"]) != spec["shape_count"]
            or sum(map(len, task["workloads"].values())) != spec["workload_count"]):
        raise ValueError(f"Unexpected frozen workload set: {path}")
    config = live_config(deepcopy(SETTINGS["search_budget"]), SETTINGS["model"], SETTINGS["effort"],
                         args.codex_home, args.credential_seconds, args.evaluator_python)
    if args.codex_bin_dir is not None:
        config["agent"]["command"].extend(("--codex-bin-dir", str(args.codex_bin_dir.resolve())))
    config["agent"].pop("readable_roots")
    config["agent"]["skills"] = {}
    for name in SETTINGS["permissions"]["skills"]:
        skill = BATCH / "skills" / name / "SKILL.md"
        config["agent"]["skills"][name] = {"file": str(skill), "sha256": digest(skill)}
    command = config["evaluator"]["command"]
    script, cache_args = strict_evaluator_args(task_id, "{phase}")
    command[2] = str(STUDY / script)
    command[command.index("--task") + 1] = task_id
    command.extend(cache_args)
    if task_id != "gdn_fwd":
        reference = path.parent.parent / "reference-workload-us.json"
        command[command.index("--reference-file") + 1] = str(reference)
        config["task"] = {
            **{k: task[k] for k in ("id", "name", "description", "axes", "inputs", "outputs", "shape_ids", "shape_set")},
            "constraints": task.get("constraints", []),
            "signature": f"candidate/candidate.py: run({', '.join(task['inputs'])}) -> {', '.join(task['outputs'])}",
            "hardware": config["task"]["hardware"],
            "correctness": {"requirements": "Match the frozen evaluator's output shapes, dtypes and numerical tolerances. Preserve all inputs. Implement the main computation in Triton, Gluon or custom CUDA."},
            "performance": config["task"]["performance"],
            "workload_ids": task["workloads"],
            "selection": {"metric": "weighted_geomean_speedup", "weights": task["weights"],
                          "reference_us": task["reference_us"]},
        }
    for key in ("search_seeds", "final_seeds", "profile"):
        config["evaluator"][key] = frozen["evaluator"][key]
    if (config["task"]["workload_ids"] != task["workloads"] or config["task"]["shape_ids"] != task["shape_ids"]
            or config["task"]["selection"]["weights"] != task["weights"]
            or config["task"]["selection"]["reference_us"] != task["reference_us"]):
        raise ValueError(f"Prototype conversion changed the frozen workload or score: {task_id}")
    config["planner"] = deepcopy(SETTINGS["planner"])
    config["planner"]["extension"] = {"allocation_mode": "dynamic", "intra_task": True,
                                       "split": spec["split"], "task_family": task_id}
    reference = Path(command[command.index("--reference-file") + 1])
    return config, {"config_path": str(path), "config_sha256": digest(path),
                    "evaluator_command": command,
                    "reference_path": str(reference),
                    "reference_sha256": digest(reference), "coverage_sha256": canonical_hash(task["workloads"])}


def configs(args):
    if SETTINGS["learning_protocol"] != "source_only":
        raise ValueError("This batch freezes learning outputs directly from the source trajectories")
    if SETTINGS["permissions"] != {"skills": SETTINGS["permissions"]["skills"],
                                   "native_subagents": False, "web_search": "disabled",
                                   "shell_network": False, "reference_candidates": []}:
        raise ValueError("This batch uses the Prototype's offline, Harness-scheduled permissions")
    result, sources = {}, {}
    for task in SETTINGS["tasks"]:
        result[task], sources[task] = base_config(task, args)
    learning = deepcopy(result["gdn_fwd"])
    learning["budget"] = deepcopy(SETTINGS["learning_budget"])
    result["learning"] = learning
    for config in result.values():
        probe = deepcopy(config)
        if os.name == "nt":
            # Validate structure on Windows without replacing the frozen Linux path.
            probe["evaluator"]["profile"]["ncu"] = sys.executable
            probe["evaluator"]["global_gpu_lock"] = str(BATCH / "probe.lock")
        validate(probe)
        configure_planner(probe, BATCH)
    return result, sources


def frozen_write(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Batch input changed. Use a new runtime directory: {path}")
    else:
        atomic_json(path, value)


def verify_inputs(runtime):
    frozen = read_json(runtime / "inputs.json")
    for file, expected in frozen["files"].items():
        if digest(Path(file)) != expected:
            raise ValueError(f"Frozen experiment input changed: {file}")
    for name, config in frozen["configs"].items():
        if read_json(runtime / "configs" / f"{name}.json") != config:
            raise ValueError(f"Generated configuration changed: {name}")
    if read_json(runtime / "splits.json") != frozen["splits"]:
        raise ValueError("Frozen split manifest changed")
    return frozen


def prepare(args, runtime):
    result, sources = configs(args)
    splits = {"tasks": {task: {"group": task, "split": spec["split"]}
                        for task, spec in SETTINGS["tasks"].items()}}
    runtime_code = {path for path in PROTOTYPE.glob("*.py") if not path.name.startswith(("test_", "verify_"))}
    harness_code = {path for path in (PROTOTYPE.parent / "experiment-tools/shape_harness").glob("*.py")
                    if not path.name.startswith("test_")}
    files = {BATCH / "settings.json", BATCH / "cache_warmup.py", Path(__file__), *runtime_code, *harness_code,
             *PROTOTYPE.joinpath("prompts").rglob("*.md"), *PROTOTYPE.joinpath("prompts").rglob("*.txt"),
             *PROTOTYPE.joinpath("prompts").rglob("*.json"),
             *(STUDY / name for name in strict_runtime_files()),
             STUDY / "justgoal_cache_resident.py",
             STUDY.parent / "justgoal-shape-qualification" / "moe.py"}
    for source in sources.values():
        files.update(Path(source[k]) for k in ("config_path", "reference_path"))
    files.update(Path(skill["file"]) for skill in result["learning"]["agent"]["skills"].values())
    if args.codex_bin_dir is not None:
        from gpu_agent_launcher import versioned_codex_files

        files.update(versioned_codex_files(args.codex_bin_dir))
    runtime.mkdir(parents=True, exist_ok=True)
    with RunLock(runtime / "batch.lock"):
        frozen_write(runtime / "inputs.json", {"settings": SETTINGS, "sources": sources, "configs": result,
                                              "splits": splits, "files": {str(p): digest(p) for p in sorted(files)}})
        frozen_write(runtime / "splits.json", splits)
        for name, config in result.items():
            frozen_write(runtime / "configs" / f"{name}.json", config)
    print(f"Prepared and validated configurations in {runtime}")


def make_jobs(stage, runtime, *, write_config=False):
    python = sys.executable
    config_dir = runtime / "configs"
    runs = runtime / "runs"
    store = runtime / "learning-store"
    if stage == "baseline":
        return [(f"{task}-dynamic", runs / f"{task}-dynamic",
                 [python, "-B", str(PROTOTYPE / "standalone.py"), "--live", "--config", str(config_dir / f"{task}.json"),
                  "--run-dir", str(runs / f"{task}-dynamic")]) for task in SETTINGS["tasks"]]
    if stage in LEARNING_STAGES:
        dev = [task for task, spec in SETTINGS["tasks"].items() if spec["split"] == "development"]
        path = runtime / "learning" / stage
        argv = [python, "-B", str(PROTOTYPE / "cross_task.py"), "--live", "--source-only", "--kind",
                LEARNING_STAGES[stage], "--config", str(config_dir / "learning.json"),
                "--run-dir", str(path), "--store", str(store), "--manifest", str(runtime / "splits.json")]
        for task in dev:
            source = runs / f"{task}-dynamic"
            if not (source / "final.json").is_file() or not read_json(source / "execution.json").get("ended_at"):
                raise ValueError(f"Development source has not finished: {source}")
            argv.extend(("--source", str(source)))
        return [(stage, path, argv)]
    labels = tuple(HOLDOUT_MODES) if stage == "holdout" else (stage.removeprefix("holdout-"),)
    task = "moe_fp8_fwd"
    baseline = runs / f"{task}-dynamic"
    if not (baseline / "final.json").is_file() or not read_json(baseline / "execution.json").get("ended_at"):
        raise ValueError("Complete the MoE Dynamic comparison first")
    baseline_config = read_json(config_dir / f"{task}.json")
    jobs, configurations = [], []
    for label in labels:
        mode = HOLDOUT_MODES[label]
        learning = runtime / "learning" / f"learn-{label}" / "learning-result.json"
        version = read_json(learning).get("version") if learning.is_file() else None
        if not version:
            raise ValueError(f"No published {label} artifact in {learning}")
        LearningStore(store, mode).read(version)
        config = deepcopy(baseline_config)
        config["planner"]["extension"].update(allocation_mode=mode, learning_store=str(store), learning_version=version)
        name = f"{task}-{label}"
        destination = config_dir / f"{name}.json"
        path = runs / name
        configurations.append((destination, config))
        jobs.append((name, path, [python, "-B", str(PROTOTYPE / "standalone.py"), "--live",
                                  "--config", str(destination), "--run-dir", str(path)]))
    if write_config:
        for destination, config in configurations:
            frozen_write(destination, config)
    return jobs


def completed(path):
    state = path / "execution.json"
    return state.is_file() and read_json(state).get("ended_at")


def needs_search(path):
    state = path / "execution.json"
    if not state.is_file():
        return True
    evidence = read_json(state)
    return not (evidence.get("ended_at") or evidence.get("stop_reason"))


def resolve_launch(job, resume):
    name, path, argv = job
    state_path = path / "execution.json"
    if completed(path):
        print(f"skip {name}: already complete", flush=True)
        return None
    if state_path.is_file():
        if name != resume:
            raise RuntimeError(f"Partial run {name}. Use --resume-job {name}")
        argv = [*argv, "--resume"]
    elif name == resume:
        raise RuntimeError(f"No retained run to resume: {name}")
    return name, path, argv


def search_tasks(stage, jobs):
    if stage in LEARNING_STAGES:
        return ()
    tasks = {}
    for _, path, argv in jobs:
        if needs_search(path):
            config = Path(argv[argv.index("--config") + 1])
            tasks[read_json(config)["task"]["id"]] = None
    return tuple(tasks)


def launch_job(runtime, job):
    name, path, argv = job
    log_dir = runtime / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{name}.log").open("a", encoding="utf-8") as log:
        print(shlex.join(argv), file=log, flush=True)
        result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode == 1 and completed(path):
        print(f"{name}: finished without verified delivery", flush=True)
        return 0
    print(f"{name}: exit {result.returncode}", flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "prepare", *STAGES))
    parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument("--codex-home", type=Path)
    parser.add_argument("--codex-bin-dir", type=Path, help="Pin a versioned Codex client when preparing this batch")
    parser.add_argument("--credential-seconds", type=int, default=3600,
                        help="Minimum remaining credential validity for the managed launcher")
    parser.add_argument("--evaluator-python", type=Path, default=DEFAULT_EVAL_PYTHON)
    parser.add_argument("--launch", action="store_true", help="Run the selected live stage")
    parser.add_argument("--resume-job", help="Resume only this named partial job")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    if (args.launch and args.stage not in STAGES) or (args.resume_job and not args.launch):
        parser.error("--launch is for experiment stages and --resume-job requires --launch")
    if args.stage in ("plan", "prepare"):
        if args.codex_home is None:
            if args.stage == "prepare":
                parser.error("prepare requires the managed --codex-home path")
            args.codex_home = Path("/path/to/experiment-codex-home")
        if args.stage == "plan":
            _, sources = configs(args)
            print(json.dumps({"settings": SETTINGS, "sources": sources}, indent=2, ensure_ascii=False))
        else:
            if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
                parser.error("Prepare real configurations inside HISTORICAL_WSL")
            prepare(args, runtime)
        return 0
    if args.launch:
        if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
            parser.error("Live execution requires HISTORICAL_WSL")
        use_frozen_gpu_environment()
    with RunLock(runtime / "batch.lock"):
        frozen = verify_inputs(runtime)
        jobs = make_jobs(args.stage, runtime, write_config=args.launch)
        if args.resume_job:
            jobs = [job for job in jobs if job[0] == args.resume_job]
            if not jobs:
                parser.error("--resume-job does not belong to the selected stage")
        if not args.launch:
            for _, _, argv in jobs:
                print(shlex.join(argv))
            return 0
        runnable = [job for original in jobs if (job := resolve_launch(original, args.resume_job)) is not None]
        task_ids = search_tasks(args.stage, runnable)
        if task_ids:
            from cache_warmup import warm_search_caches

            warm_search_caches(runtime, frozen["configs"], task_ids)
        with ThreadPoolExecutor(max_workers=SETTINGS["parallel_runs"]) as pool:
            results = list(pool.map(lambda job: launch_job(runtime, job), runnable))
        return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())
