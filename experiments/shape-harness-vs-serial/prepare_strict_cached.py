"""Prepare or verify a new DSA/MoE A/B plan using the strict compact cache."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from prepare import path_from, read, sha256
from prepare_gdn_cached import cache_root_path
from prepare_gpu_efficiency import PREPARED as PRIOR, assemble as assemble_gpu_efficiency
from prepare_justgoal import REFERENCE_FILE, SOURCE_IDENTITY, STUDY, _document, _runtime_path


PREPARED = STUDY / "prepared-justgoal-strict-cached"
STUDY_ID = "justgoal-strict-cached"
CACHE_GIB = {"dsa_decode_fwd": 21, "moe_fp8_fwd": 14}
EVALUATOR = STUDY / "justgoal_evaluator_strict.py"
DEPLOYMENT = (
    Path(__file__).resolve(),
    EVALUATOR,
    STUDY / "prepare_gdn_cached.py",
    STUDY / "justgoal_compact_cache.py",
    STUDY / "justgoal_evaluator_cached.py",
    STUDY / "justgoal_input_cache.py",
    STUDY / "justgoal_worker_cached.py",
    STUDY / "justgoal_worker_compact.py",
)


def assemble(output, evaluator_python, agent_command, cache_root, *, tasks=tuple(CACHE_GIB)):
    output = Path(output).resolve()
    cache_root = cache_root_path(cache_root)
    output_runtime = PurePosixPath(_runtime_path(output))
    if cache_root.is_relative_to(output_runtime) or output_runtime.is_relative_to(cache_root):
        raise ValueError("Keep the trusted cache and experiment output in separate directories")
    if not tasks or any(task not in CACHE_GIB for task in tasks) or len(tasks) != len(set(tasks)):
        raise ValueError("Choose DSA, MoE, or both without repeating a task")

    base = assemble_gpu_efficiency(output, evaluator_python, agent_command)
    original = base["manifest.json"]
    jobs = [job for job in original["jobs"] if base[job["config"]]["task"]["id"] in tasks]
    if len(jobs) != 2 * len(tasks):
        raise ValueError("The frozen plan must supply one A/B pair for every selected task")

    capacities = {task: CACHE_GIB[task] for task in CACHE_GIB if task in tasks}
    references = {task: base[REFERENCE_FILE][task] for task in capacities}
    identity = base[SOURCE_IDENTITY]
    identity["tasks"] = {task: identity["tasks"][task] for task in capacities}
    identity["reference_sha256"] = hashlib.sha256(_document(references).encode("utf-8")).hexdigest()
    identity["deployment_files_sha256"].update(
        {path_from(STUDY.parent, path): sha256(path) for path in DEPLOYMENT}
    )
    identity["input_cache"] = {"root": str(cache_root), "max_cache_gib": capacities}
    manifest = {"study": STUDY_ID, "workers": min(original["workers"], len(jobs)), "jobs": jobs}
    documents = {"manifest.json": manifest, SOURCE_IDENTITY: identity, REFERENCE_FILE: references}

    configs = output / "configs"
    deployment_paths = [path_from(configs, path) for path in DEPLOYMENT]
    for job in jobs:
        config = base[job["config"]]
        evaluator = config["evaluator"]
        command = list(evaluator["command"])
        command[1] = path_from(configs, EVALUATOR)
        command.extend([
            "--cache-root", str(cache_root), "--cache-phase", "{phase}",
            "--max-cache-gib", str(capacities[config["task"]["id"]]),
        ])
        config["evaluator"] = {
            **evaluator,
            "command": command,
            "provenance_files": list(dict.fromkeys([*evaluator["provenance_files"], *deployment_paths])),
        }
        documents[job["config"]] = config
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--cache-root", type=PurePosixPath, help="Trusted absolute HISTORICAL_WSL ext4 cache directory")
    parser.add_argument("--codex-home", type=PurePosixPath)
    parser.add_argument("--task", action="append", choices=tuple(CACHE_GIB),
                        help="Select one A/B pair, or omit to include both")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Verify an existing plan without running it")
    modes.add_argument("--dry-run", action="store_true",
                       help="Print the planned jobs and evaluator commands without writing")
    args = parser.parse_args()
    output = args.output.resolve()

    if args.check:
        if args.cache_root is not None or args.codex_home is not None or args.task is not None:
            parser.error("--check uses the prepared tasks, cache and Codex home settings")
        cache = read(output / SOURCE_IDENTITY)["input_cache"]
        cache_root = cache["root"]
        tasks = tuple(cache["max_cache_gib"])
        template = output
    else:
        if args.cache_root is None:
            parser.error("--cache-root is required for a new plan")
        if output.is_relative_to(PRIOR):
            parser.error("Choose a directory outside the frozen GPU-efficiency plan")
        if not args.dry_run and output.exists():
            parser.error("Choose a new output directory")
        cache_root = args.cache_root
        tasks = tuple(args.task or CACHE_GIB)
        template = PRIOR

    if not tasks or any(task not in CACHE_GIB for task in tasks):
        parser.error("The prepared input cache must identify DSA, MoE, or both")
    config = read(template / "configs" / f"{tasks[0]}-shape-r1.json")
    agent_command = list(config["agent"]["command"])
    if args.codex_home is not None:
        if not args.codex_home.is_absolute():
            parser.error("--codex-home must be an absolute HISTORICAL_WSL path")
        agent_command[agent_command.index("--codex-home") + 1] = str(args.codex_home)
    try:
        documents = assemble(output, config["evaluator"]["command"][0], agent_command, cache_root, tasks=tasks)
    except ValueError as error:
        parser.error(str(error))

    manifest = documents["manifest.json"]
    if args.dry_run:
        print(_document({
            "manifest": str(output / "manifest.json"),
            "workers": manifest["workers"],
            "jobs": [
                {**job, "limits": documents[job["config"]]["limits"],
                 "evaluator_command": documents[job["config"]]["evaluator"]["command"]}
                for job in manifest["jobs"]
            ],
        }), end="")
        return
    if args.check:
        for relative, document in documents.items():
            if (output / relative).read_bytes() != _document(document).encode("utf-8"):
                raise ValueError(f"Prepared strict cached document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, document in documents.items():
                (stage / relative).write_bytes(_document(document).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} {len(manifest['jobs'])} strict cached runs at "
          f"{output / 'manifest.json'}")


if __name__ == "__main__":
    main()
