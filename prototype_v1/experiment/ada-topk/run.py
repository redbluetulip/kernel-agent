"""Create the Ada TopK launch config or measure its host-only references."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from task import FINAL_SEEDS, SEARCH_SEEDS, SHAPES, public_task

BATCH = Path(__file__).resolve().parent
PROTOTYPE = BATCH.parents[1]
ROOT = PROTOTYPE.parent
sys.path.insert(0, str(PROTOTYPE))
from standalone import GLOBAL_GPU_LOCK, validate
from planner import configure_planner
from shape_harness.evaluation import CommandEvaluator
from shape_harness.storage import atomic_json

RUNTIME = Path("/path/to/runtime")
PYTHON = RUNTIME / "venv/bin/python"
WORKER_DEPS = RUNTIME / "experiments/local-justgoal-fixed-eval-20261103/deps"
SKILL = PROTOTYPE / "experiment/cross-task-allocation/skills/kernel-tools/SKILL.md"
AGENT_ID = "20260428_001416_codex_gpt-5.5_05_topk_bitonic"
AGENT_SOURCE = ROOT / "analysis/kernelbench_hard/topk/raw/legacy" / AGENT_ID / "solution.py"
AGENT_SHA256 = "083d5158b810296528258a3d6edfd632fdf21ae58c6e2943cf2542c810ca281e"
ATEN_SOURCE = '''import torch

def run(x, k):
    return torch.topk(x, k, dim=-1, largest=True, sorted=True)
'''
AGENT_BUILD = '''import os
from pathlib import Path
os.environ.update(CXX="/usr/bin/g++", CC="/usr/bin/gcc", MAX_JOBS="2")
_headers = sorted(str(p) for p in (Path(torch.__file__).parent.parent / "nvidia").glob("*/include"))
'''
AGENT_ADAPTER = '''

from functools import lru_cache

@lru_cache(maxsize=5)
def _model(b, n, k):
    return Model(b, n, k)

def run(x, k):
    return _model(x.shape[0], x.shape[1], k)(x)
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def evaluator_config(args):
    config = {
        "global_gpu_lock": GLOBAL_GPU_LOCK,
        "command": [str(args.evaluator_python.absolute()), "-B", str(BATCH / "evaluate.py"), "--mode", "evaluate",
                    "--candidate", "{candidate}", "--shapes", "{shapes}", "--seeds", "{seeds}",
                    "--output", "{output}", "--worker-deps", str(args.worker_deps.absolute())],
        "timeout_seconds": 600, "queue_timeout_seconds": 86400,
        "search_seeds": SEARCH_SEEDS, "final_seeds": FINAL_SEEDS, "quick_check": True,
    }
    if args.ncu is not None:
        config["profile"] = {"ncu": str(args.ncu.resolve(strict=True)), "launch_cap": 8, "capture": "evaluator"}
        config["profile_capture_seed"] = 0
    return config


def live_config(args):
    config = {
        "task": public_task(), "evaluator": evaluator_config(args), "evidence_kind": "live_codex_gpu",
        "budget": {"mode": "time_only", "active_seconds": args.active_seconds, "wall_seconds": args.wall_seconds},
        "agent": {"model": args.model, "effort": args.effort,
                  "command": [sys.executable, "-B", str(PROTOTYPE / "gpu_agent_launcher.py"),
                              "--codex-home", str(args.codex_home.resolve(strict=True)),
                              "--codex-bin-dir", str(args.codex_bin_dir.resolve(strict=True)),
                              "--credential-seconds", str(args.wall_seconds)],
                  "skills": {"kernel-tools": {"file": str(SKILL), "sha256": sha(SKILL.read_bytes())}}},
        "planner": {"mode": "p1", "proposer_count": 2, "max_workers": 2, "max_rounds": None,
                    "time_only": {"planning_seconds": 300, "worker_seconds": 3600},
                    "extension": {"allocation_mode": "dynamic", "intra_task": True,
                                  "split": "development", "task_family": "rowwise_selection"}},
    }
    validate(config)
    # Validate the default prompts and the extension without serializing runtime-derived fields.
    configure_planner(deepcopy(config), args.output.resolve().parent)
    return config


def prepare_agent_source(*, preserve_subnormals):
    original = AGENT_SOURCE.read_bytes()
    if sha(original) != AGENT_SHA256:
        raise ValueError("The published Codex TopK artifact changed")
    code = original.decode("utf-8")
    code = code.replace("_ext = torch.utils", AGENT_BUILD + "\n_ext = torch.utils", 1)
    code = code.replace('    with_cuda=True,', '    extra_include_paths=_headers,\n    with_cuda=True,', 1)
    if preserve_subnormals:
        code = code.replace('        "--use_fast_math",',
                            '        "--use_fast_math",\n        "--ftz=false",', 1)
    return code + AGENT_ADAPTER


def measure(args):
    root = args.output.resolve()
    sources = {"aten": ATEN_SOURCE, "codex_gpt55": prepare_agent_source(preserve_subnormals=True),
               "codex_gpt55_original_ftz": prepare_agent_source(preserve_subnormals=False)}
    root.mkdir(parents=True, exist_ok=False)
    dirs = {}
    for name, source in sources.items():
        dirs[name] = root / "private-sources" / name
        dirs[name].mkdir(parents=True)
        (dirs[name] / "candidate.py").write_text(source, encoding="utf-8", newline="\n")
    schedule = ("aten", "codex_gpt55", "codex_gpt55", "aten")
    engine = CommandEvaluator(evaluator_config(args), list(SHAPES))
    results = {name: [] for name in dict.fromkeys(schedule)}
    original = "codex_gpt55_original_ftz"
    original_check = engine.check(dirs[original], root / "00-codex-original-ftz", "b128-n4096-k1")
    print(f"00 {original}: {original_check['status']}", flush=True)
    for index, name in enumerate(schedule, start=1):
        measurement = engine.evaluate(dirs[name], root / f"{index:02d}-{name}", phase="final")
        results[name].append(measurement)
        print(f"{index:02d} {name}: {measurement['status']}", flush=True)
    summary = {"schedule": schedule, "final_seeds": FINAL_SEEDS, "rounds": results,
               "original_ftz_diagnostic": original_check,
               "code_adaptation": "GCC and CUDA headers, cached model construction and run(x, k) ABI. The scored Codex replay additionally sets --ftz=false for the full finite FP32 contract.",
               "source_sha256": {name: sha((path / "candidate.py").read_bytes()) for name, path in dirs.items()},
               "published_codex_source_sha256": AGENT_SHA256,
               "protocol_sha256": {file: sha((BATCH / file).read_bytes()) for file in
                                   ("task.py", "evaluate.py", "worker_entry.py", "run.py")}}
    passed = all(item["status"] == "ok" for runs in results.values() for item in runs)
    if passed:
        medians = {name: {shape: statistics.median(
            value for item in runs for value in item["raw_result"]["shapes"][shape]["candidate"]["samples_us"])
                          for shape in SHAPES} for name, runs in results.items()}
        summary["median_us"] = medians
        summary["aten_over_codex_geomean"] = math.exp(statistics.mean(
            math.log(medians["aten"][s] / medians["codex_gpt55"][s]) for s in SHAPES))
    atomic_json(root / "baseline-summary.json", summary)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    choices.add_parser("plan", help="Display the public task without CUDA or model access")
    prepare = choices.add_parser("prepare", help="Generate a future live launch config without starting a model")
    prepare.add_argument("--codex-home", required=True, type=Path)
    prepare.add_argument("--codex-bin-dir", required=True, type=Path)
    prepare.add_argument("--active-seconds", required=True, type=int)
    prepare.add_argument("--wall-seconds", required=True, type=int)
    prepare.add_argument("--model", default="gpt-6.2-sol")
    prepare.add_argument("--effort", default="high")
    baseline = choices.add_parser("baseline", help="Measure ATen and the published Codex kernel without a model")
    for command in (prepare, baseline):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--evaluator-python", type=Path, default=PYTHON)
        command.add_argument("--worker-deps", type=Path, default=WORKER_DEPS)
        command.add_argument("--ncu", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(public_task(), ensure_ascii=False, indent=2))
    elif args.action == "prepare":
        config = live_config(args)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
    else:
        return measure(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
