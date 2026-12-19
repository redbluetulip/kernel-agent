"""Assemble or check the six-run GDN pilot without launching a model or evaluator."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile


LINUX_ROOT = "/path/to/runtime"
STUDY = Path(__file__).resolve().parent
PREPARED = STUDY / "prepared-isolated-eval"
WSL_RUN = os.environ.get("WSL_DISTRO_NAME") == "HISTORICAL_WSL" and os.name == "posix"
DOCUMENTATION = STUDY / "toolchain-reference.md"
NCU = "/opt/nvidia/nsight-compute/2024.3.2/ncu"
NVCC = "/usr/local/cuda-12.6/bin/nvcc"
# Offline Windows checks read the mirror. The isolated evaluator uses the
# original ext4 benchmark and GPU lock shared with older experiments.
HISTORY_DEPLOYMENT = PurePosixPath(LINUX_ROOT) / "experiments/local-justgoal-fixed-eval-20261103"
HISTORY = Path(HISTORY_DEPLOYMENT) if WSL_RUN else STUDY.parent / HISTORY_DEPLOYMENT.name
ISOLATION = STUDY.parent / "local-kernel-information-astra-medium-20261104"
PUBLIC_TASK = "plans/strong-multishape-v1/gdn_fwd-multi-all3-rep1.task.json"
SHAPES = ("t30_n1", "t5709_n2", "t8192_n20")
ORDER = ("serial-r1", "shape-r1", "shape-r2", "serial-r2", "serial-r3", "shape-r3")
PINNED = {
    PUBLIC_TASK: "dcda2ec62e231a5ecdfa2e94f6316dd160ffde5cc8d02fefa4c0e958625b17b6",
    "baseline-selection.json": "6b16e9ab1eea9f00bbef8bceeb72f4466a549cb7e11cdb71a525dfa19c92f275",
    "data/provenance.json": "24d2f6ba8ab89949a106e2421077499159bb25923ea86daaede24187ad6c8181",
    "evaluate.py": "80bcd49c7eed36eb006d0c4c33f6a87efc9fb9bd240a4c9dbb834900e0486585",
    "tasks.py": "1aaa04e54d26b7c94d45ee1acd9746ac9a5f66519024110c76069131d58c54c7",
    "requirements-extra.txt": "2bf5a1980955b90ecdf505380a4d7ccbdf273e0505a1dca3e41f73040accc600",
}
FLA_PACKAGE_SHA256 = "5ebc0e6af50aa222debbc93e8fd17fbc6c14ba3a12ff77dea965d28fc603fd91"
FLA_COMMIT = "cf9f520fcfef873534132e65e61e12d36b77ab62"
COMMON_GOAL = (
    "Implement candidate/candidate.py with run(**named_inputs) for RTX 4060 Laptop, sm_89, 8 GiB. "
    "Return both specified tensors with exact shapes, dtypes and device; preserve all inputs. "
    "Use Triton or custom CUDA for the main computation. PyTorch allocation and host launch setup "
    "are allowed. Implement the main computation yourself. BF16 atol=0.01, rtol=0.02; "
    "FP32 atol=0.0002, rtol=0.002. All outputs on all three shapes must pass. "
    "Optimize the equal-weight geometric mean of per-shape speedups relative to the frozen "
    "reference latencies. A reference target is a geometric mean of at least 1.2 with each "
    "shape at least 1.0. The search has two effective hours, excluding time waiting for the GPU. "
    "Choose your implementation, workflow and internal shape dispatch. Save and evaluate promising "
    "complete versions during each turn, and keep improving the complete workload after reaching a performance milestone. "
    "Submit each version you want considered with python evaluate.py. Only a successful full-workload "
    "evaluation completed before the search deadline qualifies a version for selection. You may run "
    "python evaluate.py profile --shape SHAPE_ID for optional NCU diagnostics on one listed shape. "
    "See toolchain.md for the local runtime and official API notes. Use the provided evaluate.py tool for "
    "all GPU feedback. Do not access the GPU directly, read reference/baseline source, or use external solutions."
)
NATIVE_GOAL = (
    "Keep improving the complete GDN prefill implementation for all three assigned shapes under the "
    "two-hour effective search budget. Use the shared task, correctness and performance requirements. "
    "Save and evaluate promising implementations during the run. Reaching the reference performance target "
    "is a milestone. Use the remaining search budget to keep improving. You may nominate a measured valid "
    "implementation for the final record with python evaluate.py recommend CANDIDATE_ID."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_from(base, target):
    if target.is_relative_to(HISTORY):
        return str(HISTORY_DEPLOYMENT / target.relative_to(HISTORY).as_posix())
    try:
        return Path(os.path.relpath(target, start=base)).as_posix()
    except ValueError:  # A Windows temporary output may be on a different drive.
        return target.as_posix()


def launcher_path():
    path = STUDY / "isolated_app_server.py"
    if os.name == "nt":
        return str(PurePosixPath("/mnt") / path.drive[0].lower() / path.relative_to(path.anchor).as_posix())
    return str(path)


def source_identity():
    """Check the historical task, inputs, timing code and pinned FLA library before planning."""
    baseline = read(HISTORY / "baseline-selection.json")
    data = read(HISTORY / "data/provenance.json")["tasks"]["gdn_fwd"]["files"]
    pins = {**PINNED, **baseline["wrapper_sha256"]}
    pins.update({f"data/gdn_fwd/{name}": value for name, value in data.items()})
    for name, expected in pins.items():
        if sha256(HISTORY / name) != expected:
            raise ValueError(f"Frozen benchmark file changed: {name}")
    fla = HISTORY / "vendor/fla/fla"
    files = {p.relative_to(HISTORY).as_posix(): sha256(p) for p in fla.rglob("*.py")}
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != FLA_PACKAGE_SHA256:
        raise ValueError("Frozen FLA Python package changed")
    refs = baseline["tasks"]["gdn_fwd"]
    if any(refs[s]["commit"] != FLA_COMMIT for s in SHAPES):
        raise ValueError("FLA reference commit changed")
    deployment = [STUDY / "isolated_app_server.py", STUDY / "isolated_evaluator.py",
                  STUDY / "candidate_worker.py", DOCUMENTATION, ISOLATION / "sandbox.py",
                  ISOLATION / "runtime-env.json"]
    identity = {
        "historical_benchmark": HISTORY.name,
        "historical_files_sha256": pins,
        "fla_commit": FLA_COMMIT,
        "fla_package_python_files": len(files),
        "fla_package_sha256": FLA_PACKAGE_SHA256,
        "reference_source": "baseline-selection.json / tasks / gdn_fwd / qualification_median_us",
        "deployment_files_sha256": {path_from(STUDY.parent, p): sha256(p) for p in deployment},
    }
    return identity, refs, [HISTORY / name for name in sorted(pins)] + deployment


def verify_toolchain(evaluator_python):
    """Report installed tools from executable versions and package metadata only."""
    checks = [
        ([NCU, "--version"], "Version 2024.3.2.0 (build 34861637)"),
        ([NVCC, "--version"], "V12.6.85"),
        ([evaluator_python, "--version"], "Python 3.10.12"),
        (["/usr/bin/ninja", "--version"], "1.10.1"),
        (["/usr/bin/g++", "-dumpfullversion"], "11.4.0"),
        ([LINUX_ROOT + "/bin/codex", "--version"], "codex-cli 0.163.0"),
        ([evaluator_python, "-c", "from importlib.metadata import version; print(version('torch'), version('triton'))"],
         "2.9.1+cu126 3.5.1"),
    ]
    for command, expected in checks:
        output = subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
        if expected not in output:
            raise ValueError(f"Unexpected tool version for {command[0]}: {output}")
        print(f"{command[0]}: {expected}")


def assemble(output, evaluator_python, agent_command):
    identity, refs, sources = source_identity()
    task = read(HISTORY / PUBLIC_TASK)
    if tuple(task["shape_set"]) != SHAPES or "reference" in task:
        raise ValueError("Unexpected public task contract")
    task.update(
        id="gdn_fwd",
        description=task["description"] + " " + COMMON_GOAL,
        shape_ids=list(SHAPES),
        weights={s: 1 / len(SHAPES) for s in SHAPES},
        reference_us={s: refs[s]["qualification_median_us"] for s in SHAPES},
    )
    config_dir = output / "configs"
    common_evaluator = {
        "kind": "command",
        "command": [
            evaluator_python, path_from(config_dir, STUDY / "isolated_evaluator.py"), "--mode", "evaluate",
            "--benchmark-root", str(HISTORY_DEPLOYMENT),
            "--task", "gdn_fwd", "--candidate", "{candidate}", "--shapes", "{shapes}",
            "--seeds", "{seeds}", "--output", "{output}",
        ],
        "global_gpu_lock": path_from(config_dir, HISTORY / "gpu.lock"),
        "budget_mode": "time_only",
        "search_seeds": [0, 1, 2],
        "final_seeds": [101, 102, 103],
        "diagnostics": True,
        "profile": {"ncu": NCU, "launch_cap": 8, "capture": "evaluator"},
        "provenance_files": [path_from(config_dir, p) for p in sources] + ["../source-identity.json"],
    }
    agent = {
        "backend": "codex", "model": "gpt-6-astra", "effort": "medium",
        "restrict_read_access": True,
        "readable_roots": read(ISOLATION / "runtime-env.json")["read_only_runtime_paths"],
        "command": agent_command,
        "documentation": path_from(config_dir, DOCUMENTATION),
    }
    jobs, documents = [], {"source-identity.json": identity}
    for run_id in ORDER:
        arm, repetition = run_id.split("-r")
        filename = f"configs/{run_id}.json"
        arm_agent = agent
        if arm == "serial":
            arm_agent = {**agent, "native_goal": NATIVE_GOAL, "command": [*agent_command, "--enable-goals"]}
        documents[filename] = {
            "version": 1, "task": task, "initial_candidates": [],
            "initialization": {"from_scratch": True, "generated_candidates": 0},
            "search": {"workflow": "single_session" if arm == "serial" else "parent_search",
                       "auto_evaluate_submission": False,
                       "implementation_only_bundle": True,
                       "policy": "shape_softmax", "capacity": 8, "temperature": 0.25,
                       "epsilon": 0.1, "seed": 1100 + int(repetition)},
            "limits": {"mode": "time_only", "max_active_seconds": 7200},
            "validation": {"repetitions": 3}, "agent": arm_agent,
            "evaluator": common_evaluator,
        }
        jobs.append({"id": run_id, "config": filename, "run_dir": f"runs/{run_id}"})
    documents["manifest.json"] = {"workers": 3, "jobs": jobs}
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    parser.add_argument("--evaluator-python", default=LINUX_ROOT + "/venv/bin/python")
    parser.add_argument("--agent-command-json", help="Deployment's complete app-server wrapper argv as a JSON array")
    parser.add_argument("--check", action="store_true", help="Verify an existing plan and inputs without writing")
    parser.add_argument("--verify-toolchain", action="store_true", help="Read HISTORICAL_WSL executable and package versions, then exit")
    args = parser.parse_args()
    if args.verify_toolchain:
        if not WSL_RUN:
            parser.error("Verify the installed toolchain inside HISTORICAL_WSL")
        verify_toolchain(args.evaluator_python)
        return
    command = json.loads(args.agent_command_json) if args.agent_command_json else ["/usr/bin/python3", launcher_path()]
    if not isinstance(command, list) or not command or not all(isinstance(s, str) and s for s in command):
        parser.error("Agent command must be a nonempty JSON array of nonempty strings")
    output = args.output.resolve()
    documents = assemble(output, args.evaluator_python, command)
    if args.check:
        for relative, expected in documents.items():
            if read(output / relative) != expected:
                raise ValueError(f"Prepared document differs: {relative}")
    else:
        if output.exists():
            parser.error(f"Output already exists: {output}. Use --check or select a new directory.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as staging:
            stage = Path(staging) / "plan"
            (stage / "configs").mkdir(parents=True)
            for relative, document in documents.items():
                (stage / relative).write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8", newline="\n")
            stage.rename(output)
    print(f"{'Verified' if args.check else 'Prepared'} six runs: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
