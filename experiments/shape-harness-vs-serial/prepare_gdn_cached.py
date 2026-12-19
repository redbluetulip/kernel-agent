"""Prepare or verify a new six-hour GDN A/B plan using the trusted input cache."""

import argparse
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from prepare import path_from, read, sha256
from prepare_gdn_six_hour import PREPARED as PRIOR, assemble as assemble_gdn
from prepare_justgoal import SOURCE_IDENTITY, STUDY, _document, _runtime_path


PREPARED = STUDY / "prepared-gdn-cached"
STUDY_ID = "gdn-six-hour-cached"
EVALUATOR = STUDY / "justgoal_evaluator_cached.py"
DEPLOYMENT = (
    Path(__file__).resolve(),
    EVALUATOR,
    STUDY / "justgoal_input_cache.py",
    STUDY / "justgoal_worker_cached.py",
    STUDY / "run_gdn_cached.py",
)


def cache_root_path(value):
    root = PurePosixPath(value)
    if (root.anchor != "/" or root == PurePosixPath("/") or ".." in root.parts
            or root.is_relative_to("/mnt") or any(char in str(root) for char in "\\\r\n\0{}")):
        raise ValueError("Provide an absolute cache directory on HISTORICAL_WSL ext4, outside /mnt")
    return root


def assemble(output, evaluator_python, agent_command, cache_root, *, full_diagnostics=False,
             reuse_successful_search=False):
    output = Path(output).resolve()
    cache_root = cache_root_path(cache_root)
    output_runtime = PurePosixPath(_runtime_path(output))
    if cache_root.is_relative_to(output_runtime) or output_runtime.is_relative_to(cache_root):
        raise ValueError("Keep the trusted cache and experiment output in separate directories")

    documents = assemble_gdn(output, evaluator_python, agent_command)
    manifest = documents["manifest.json"]
    manifest["study"] = STUDY_ID
    identity = documents[SOURCE_IDENTITY]
    identity["deployment_files_sha256"].update(
        {path_from(STUDY.parent, path): sha256(path) for path in DEPLOYMENT}
    )
    identity["input_cache"] = {
        "root": str(cache_root),
        "full_diagnostics": full_diagnostics,
        "reuse_successful_search": reuse_successful_search,
    }

    configs = output / "configs"
    for job in manifest["jobs"]:
        evaluator = documents[job["config"]]["evaluator"]
        command = list(evaluator["command"])
        command[1] = path_from(configs, EVALUATOR)
        command.extend(["--cache-root", str(cache_root), "--cache-phase", "{phase}"])
        if full_diagnostics:
            command.append("--full-diagnostics")
        evaluator["command"] = command
        evaluator["reuse_successful_search"] = reuse_successful_search
        evaluator["provenance_files"] = list(dict.fromkeys(
            [*evaluator["provenance_files"], *(path_from(configs, path) for path in DEPLOYMENT)]
        ))
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--cache-root", type=PurePosixPath, help="Trusted absolute HISTORICAL_WSL ext4 cache directory")
    parser.add_argument("--codex-home", type=PurePosixPath)
    parser.add_argument("--full-diagnostics", action="store_true",
                        help="Keep full rejection feedback and the original profile correctness scope")
    parser.add_argument("--reuse-successful-search", action="store_true",
                        help="Reuse successful exact search submissions within each run")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Verify an existing cached plan without running it")
    modes.add_argument("--dry-run", action="store_true",
                       help="Print the planned jobs and evaluator commands without writing")
    args = parser.parse_args()
    output = args.output.resolve()

    cache_root = args.cache_root
    full_diagnostics = args.full_diagnostics
    reuse_successful_search = args.reuse_successful_search
    if args.check:
        if cache_root is not None or args.codex_home is not None or full_diagnostics or reuse_successful_search:
            parser.error("--check uses the prepared cache, evaluator policy and Codex home settings")
        cache = read(output / SOURCE_IDENTITY)["input_cache"]
        cache_root = cache["root"]
        full_diagnostics = cache["full_diagnostics"]
        reuse_successful_search = cache["reuse_successful_search"]
        if type(full_diagnostics) is not bool or type(reuse_successful_search) is not bool:
            parser.error("The prepared evaluator policy settings must be booleans")
    else:
        if cache_root is None:
            parser.error("--cache-root is required for a new plan")
        if output.is_relative_to(PRIOR):
            parser.error("Choose a directory outside the frozen six-hour plan")
        if not args.dry_run and output.exists():
            parser.error("Choose a new output directory")

    template = output if args.check else PRIOR
    config = read(template / "configs" / "gdn_fwd-shape-r1.json")
    agent_command = list(config["agent"]["command"])
    if args.codex_home is not None:
        if not args.codex_home.is_absolute():
            parser.error("--codex-home must be an absolute HISTORICAL_WSL path")
        agent_command[agent_command.index("--codex-home") + 1] = str(args.codex_home)
    try:
        documents = assemble(output, config["evaluator"]["command"][0], agent_command, cache_root,
                             full_diagnostics=full_diagnostics, reuse_successful_search=reuse_successful_search)
    except ValueError as error:
        parser.error(str(error))

    if args.dry_run:
        manifest = documents["manifest.json"]
        print(_document({
            "manifest": str(output / "manifest.json"),
            "workers": manifest["workers"],
            "jobs": [
                {**job, "limits": documents[job["config"]]["limits"],
                 "reuse_successful_search": reuse_successful_search,
                 "evaluator_command": documents[job["config"]]["evaluator"]["command"]}
                for job in manifest["jobs"]
            ],
        }), end="")
        return
    if args.check:
        for relative, document in documents.items():
            if (output / relative).read_bytes() != _document(document).encode("utf-8"):
                raise ValueError(f"Prepared GDN cached document differs: {relative}")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            stage = Path(directory) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, document in documents.items():
                (stage / relative).write_bytes(_document(document).encode("utf-8"))
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} cached GDN A/B at {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
