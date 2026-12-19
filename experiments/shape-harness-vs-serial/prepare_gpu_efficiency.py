"""Prepare the next A/B batch with phased GPU locking and optional diagnostics."""

import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from prepare import path_from, read, sha256
from prepare_justgoal import SOURCE_IDENTITY, STUDY, _document
from prepare_managed_auth import PREPARED as PRIOR, assemble as assemble_managed_auth


PREPARED = STUDY / "prepared-justgoal-gpu-efficiency"
EVALUATOR = STUDY / "justgoal_evaluator_prepared.py"
DEPLOYMENT = (Path(__file__).resolve(), EVALUATOR, STUDY / "justgoal_worker_prepared.py")


def assemble(output, evaluator_python, agent_command):
    configs = Path(output).resolve() / "configs"
    documents = assemble_managed_auth(output, evaluator_python, agent_command)
    identity = documents[SOURCE_IDENTITY]
    identity["deployment_files_sha256"].update(
        {path_from(STUDY.parent, file): sha256(file) for file in DEPLOYMENT}
    )
    for job in documents["manifest.json"]["jobs"]:
        config = documents[job["config"]]
        config["agent"] = {**config["agent"], "allow_subagents": True}
        evaluator = config["evaluator"]
        command = list(evaluator["command"])
        command[1] = path_from(configs, EVALUATOR)
        config["evaluator"] = {
            **evaluator, "command": command, "prepare_before_gpu_lock": True, "quick_check": True,
            "provenance_files": [*evaluator["provenance_files"], *(path_from(configs, file) for file in DEPLOYMENT)],
        }
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--codex-home", type=PurePosixPath)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.check and output.exists():
        parser.error("Choose a new output directory")
    if args.check and args.codex_home is not None:
        parser.error("--check uses the prepared Codex home")
    template = output if args.check else PRIOR
    job = next(job for job in read(template / "manifest.json")["jobs"] if "-shape-" in job["id"])
    config = read(template / job["config"])
    command = list(config["agent"]["command"])
    if args.codex_home is not None:
        if not args.codex_home.is_absolute():
            parser.error("--codex-home must be an absolute HISTORICAL_WSL path")
        command[command.index("--codex-home") + 1] = str(args.codex_home)
    documents = assemble(output, config["evaluator"]["command"][0], command)
    if args.check:
        for relative, value in documents.items():
            if (output / relative).read_bytes() != _document(value).encode("utf-8"):
                raise ValueError(f"Prepared study document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, value in documents.items():
                (stage / relative).write_bytes(_document(value).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} {len(documents['manifest.json']['jobs'])} runs at {output}")


if __name__ == "__main__":
    main()
