"""Prepare a new JustGoal batch with one trusted credential refresh owner."""

import argparse
from pathlib import Path, PurePosixPath
import tempfile

from prepare import LINUX_ROOT, path_from, read, sha256
from prepare_justgoal import STUDY, SOURCE_IDENTITY, _document, _runtime_path
from prepare_justgoal import assemble as assemble_justgoal


PREPARED = STUDY / "prepared-justgoal-managed-auth"
LAUNCHER = STUDY / "isolated_app_server_managed_auth.py"
AUTH_SOURCES = (Path(__file__).resolve(), LAUNCHER, STUDY / "codex_auth_broker.py",
                STUDY / "check_codex_auth.py")
MINIMUM_SECONDS = 6 * 7200 + 900


def uses_managed_auth(command):
    return len(command) > 1 and command[1] == _runtime_path(LAUNCHER)


def assemble(output, evaluator_python, agent_command):
    if not uses_managed_auth(agent_command):
        raise ValueError("Expected the managed-auth launcher")
    documents = assemble_justgoal(output, evaluator_python, agent_command)
    jobs = documents["manifest.json"]["jobs"]
    search_seconds = sum(documents[job["config"]]["limits"]["max_active_seconds"] for job in jobs)
    minimum_index = agent_command.index("--min-remaining-seconds") + 1
    if int(agent_command[minimum_index]) < search_seconds + 900:
        raise ValueError("Managed-auth lifetime must cover the batch search windows and startup margin")
    deployment = documents[SOURCE_IDENTITY]["deployment_files_sha256"]
    deployment.update({path_from(STUDY.parent, path): sha256(path) for path in AUTH_SOURCES})
    configs = Path(output).resolve() / "configs"
    for job in jobs:
        provenance = documents[job["config"]]["evaluator"]["provenance_files"]
        provenance.extend(path_from(configs, path) for path in AUTH_SOURCES)
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--codex-home", type=PurePosixPath, help="Signed-in HISTORICAL_WSL Codex home")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    evaluator_python = LINUX_ROOT + "/venv/bin/python"
    if args.check:
        manifest = read(output / "manifest.json")
        first_job = next(job for job in manifest["jobs"] if "-shape-" in job["id"])
        first = read(output / first_job["config"])
        evaluator_python = first["evaluator"]["command"][0]
        agent_command = first["agent"]["command"]
    else:
        if args.codex_home is None or not args.codex_home.is_absolute():
            parser.error("Provide the signed-in Codex home as an absolute HISTORICAL_WSL path")
        if output.exists():
            parser.error("Choose a new output directory")
        agent_command = ["/usr/bin/python3", _runtime_path(LAUNCHER),
                         "--codex-home", str(args.codex_home),
                         "--min-remaining-seconds", str(MINIMUM_SECONDS)]
    documents = assemble(output, evaluator_python, agent_command)
    if args.check:
        for relative, expected in documents.items():
            if (output / relative).read_bytes() != _document(expected).encode("utf-8"):
                raise ValueError(f"Prepared study document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            stage = Path(folder) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, value in documents.items():
                (stage / relative).write_bytes(_document(value).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} {len(documents['manifest.json']['jobs'])} runs at {output}")


if __name__ == "__main__":
    main()
