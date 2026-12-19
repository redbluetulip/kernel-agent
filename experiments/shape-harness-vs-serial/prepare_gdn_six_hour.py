"""Freeze the standalone six-hour GDN A/B comparison."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from prepare import path_from, read, sha256
from prepare_gpu_efficiency import PREPARED as PRIOR, assemble as assemble_gpu_efficiency
from prepare_justgoal import REFERENCE_FILE, SOURCE_IDENTITY, STUDY, _document


STUDY_ID = "gdn-six-hour"
TASK = "gdn_fwd"
PREPARED = STUDY / "prepared-gdn-six-hour-20261128"
ACTIVE_SECONDS = 6 * 3600


def assemble(output, evaluator_python, agent_command):
    output = Path(output).resolve()
    base = assemble_gpu_efficiency(output, evaluator_python, agent_command)
    jobs = [job for job in base["manifest.json"]["jobs"] if base[job["config"]]["task"]["id"] == TASK]
    if len(jobs) != 2:
        raise ValueError("The six-hour comparison requires one GDN A/B pair")
    lifetime_index = agent_command.index("--min-remaining-seconds") + 1
    if int(agent_command[lifetime_index]) < ACTIVE_SECONDS * len(jobs) + 900:
        raise ValueError("Managed login lifetime is shorter than the batch search budget and margin")

    references = {TASK: base[REFERENCE_FILE][TASK]}
    identity = base[SOURCE_IDENTITY]
    identity["tasks"] = {TASK: identity["tasks"][TASK]}
    identity["reference_sha256"] = hashlib.sha256(_document(references).encode("utf-8")).hexdigest()
    generator = Path(__file__).resolve()
    identity["deployment_files_sha256"][path_from(STUDY.parent, generator)] = sha256(generator)

    documents = {
        "manifest.json": {"study": STUDY_ID, "workers": 2, "jobs": jobs},
        SOURCE_IDENTITY: identity,
        REFERENCE_FILE: references,
    }
    for job in jobs:
        config = base[job["config"]]
        task = config["task"]
        description = task["description"].replace("two effective hours", "six effective hours")
        if description == task["description"]:
            raise ValueError("The inherited prompt no longer has the expected budget wording")
        config["task"] = {**task, "description": description}
        config["limits"]["max_active_seconds"] = ACTIVE_SECONDS
        agent = config["agent"]
        if "native_goal" in agent:
            goal = agent["native_goal"].replace("two-hour effective search budget", "six-hour effective search budget")
            if goal == agent["native_goal"]:
                raise ValueError("The inherited native Goal no longer has the expected budget wording")
            agent["native_goal"] = goal
        config["evaluator"]["provenance_files"].append(path_from(output / "configs", generator))
        documents[job["config"]] = config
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
    config = read(template / "configs" / "gdn_fwd-shape-r1.json")
    command = list(config["agent"]["command"])
    if args.codex_home is not None:
        if not args.codex_home.is_absolute():
            parser.error("--codex-home must be an absolute HISTORICAL_WSL path")
        command[command.index("--codex-home") + 1] = str(args.codex_home)
    documents = assemble(output, config["evaluator"]["command"][0], command)
    if args.check:
        for relative, document in documents.items():
            if (output / relative).read_bytes() != _document(document).encode("utf-8"):
                raise ValueError(f"Prepared study document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, document in documents.items():
                (stage / relative).write_bytes(_document(document).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} GDN A/B at {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
