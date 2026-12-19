"""Prepare a Paged Decode run or evaluate host-only public references."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import sys

from task import FINAL_SEEDS, SEARCH_SEEDS, SHAPES, public_task

BATCH = Path(__file__).resolve().parent
PROTOTYPE = BATCH.parents[1]
sys.path.insert(0, str(PROTOTYPE))
from standalone import GLOBAL_GPU_LOCK, validate
from planner import configure_planner
from shape_harness.evaluation import CommandEvaluator
from shape_harness.storage import atomic_json

RUNTIME = Path("/path/to/runtime")
VENDOR = RUNTIME / "experiments/benchmark-intake-20261211"
DEFAULT_PYTHON = RUNTIME / "venv/bin/python"
DEFAULT_DEPS = RUNTIME / "experiments/local-justgoal-fixed-eval-20261103/deps"
SKILL = PROTOTYPE / "experiment/cross-task-allocation/skills/kernel-tools/SKILL.md"
PUBLIC_SOURCE = PROTOTYPE / "research/benchmark-intake-20261211/published/deepseek-v4-flash-paged.py"
PUBLIC_SHA256 = "ccd0074866bd124ce0db1512fa9b664de6a0e2f5fe49e65f5c609350e446d0e8"
AGENT_NAME = "deepseek_v4_flash"
PROTOCOL_FILES = ("task.py", "evaluate.py", "wall_timing.py", "run.py")
MARKER = "# The host evaluator selects the reference outside this source snapshot.\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evaluator_config(args):
    config = {
        "global_gpu_lock": GLOBAL_GPU_LOCK,
        "command": [str(args.evaluator_python.absolute()), "-B", str(BATCH / "evaluate.py"),
                    "--mode", "evaluate", "--candidate", "{candidate}", "--shapes", "{shapes}", "--seeds", "{seeds}",
                    "--output", "{output}", "--worker-deps", str(args.worker_deps.absolute())],
        "timeout_seconds": 1200, "queue_timeout_seconds": 86400,
        "search_seeds": SEARCH_SEEDS, "final_seeds": FINAL_SEEDS, "quick_check": True,
    }
    if args.ncu:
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
                  "skills": {"kernel-tools": {"file": str(SKILL), "sha256": digest(SKILL.read_bytes())}}},
        "planner": {"mode": "p1", "proposer_count": 2, "max_workers": 2, "max_rounds": None,
                    "time_only": {"planning_seconds": 300, "worker_seconds": 3600},
                    "extension": {"allocation_mode": "dynamic", "intra_task": True,
                                  "split": "development", "task_family": "paged_attention"}},
    }
    validate(config)
    configure_planner(deepcopy(config), args.output.resolve().parent)
    return config


def agent_source():
    original = PUBLIC_SOURCE.read_bytes()
    if digest(original) != PUBLIC_SHA256:
        raise ValueError("Published DeepSeek source hash mismatch")
    original_text = original.decode("utf-8")
    masked = "            mask=mask[:, None],\n"
    if original_text.count(masked) != 2:
        raise ValueError("Expected the two masked K/V loads in the published artifact")
    # Explicitly zero padding so exp_score=0 never multiplies an unspecified masked value.
    portable = original_text.replace(masked, "            mask=mask[:, None], other=0.0,\n")
    lengths = {(b, h, hkv, d, (length + page - 1) // page, page): length
               for b, h, hkv, d, length, page in SHAPES.values()}
    return portable + f'''

from functools import lru_cache

_lengths = {lengths!r}

@lru_cache(maxsize=5)
def _model(b, h, hkv, d, lmax, page):
    return Model(b, h, hkv, d, lmax, page)

def run(query, kv_cache, block_table, seq_lens):
    b, h, d = query.shape
    _, page, hkv, _ = kv_cache.shape
    length = _lengths[b, h, hkv, d, block_table.shape[1], page]
    return _model(b, h, hkv, d, length, page)(query, kv_cache, block_table, seq_lens)
'''


def measure(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    expert_name = "flashinfer_fa2" if args.tensor_cores else "flashinfer_decode"
    frozen_protocol = {name: digest((BATCH / name).read_bytes()) for name in PROTOCOL_FILES}
    sources = {AGENT_NAME: agent_source(), expert_name: MARKER}
    stage = root / "private-sources"
    for impl, code in sources.items():
        directory = stage / impl
        directory.mkdir(parents=True)
        (directory / "candidate.py").write_text(code, encoding="utf-8", newline="\n")
    base = evaluator_config(args)
    expert = deepcopy(base)
    for path in (args.flashinfer, args.flashinfer_extras):
        expert["command"].extend(("--expert", str(path.resolve(strict=True))))
    expert["command"].extend(("--expert-scratch", str(args.flashinfer_workspace.resolve(strict=True))))
    if args.tensor_cores:
        expert["command"].append("--tensor-cores")
    engines = {name: CommandEvaluator(cfg, list(SHAPES)) for name, cfg in
               ((expert_name, expert), (AGENT_NAME, base))}
    schedule = (expert_name, AGENT_NAME, AGENT_NAME, expert_name)
    results = {name: [] for name in engines}
    for index, name in enumerate(schedule, start=1):
        measured = engines[name].evaluate(stage / name, root / f"{index:02d}-{name}", phase="final")
        results[name].append(measured)
        print(f"{index:02d} {name}: {measured['status']}", flush=True)
    summary = {"schedule": schedule, "final_seeds": FINAL_SEEDS, "rounds": results,
               "published_agent_sha256": PUBLIC_SHA256,
               "agent_adaptation": "Both masked loads use other=0.0. The wrapper caches only Model construction by Shape and forwards all four original inputs.",
               "measured_sources_sha256": {name: digest((stage / name / "candidate.py").read_bytes()) for name in sources},
               "protocol_sha256": frozen_protocol,
               "protocol_unchanged": all(digest((BATCH / name).read_bytes()) == expected
                                         for name, expected in frozen_protocol.items())}
    passed = summary["protocol_unchanged"] and all(row["status"] == "ok" for rounds in results.values() for row in rounds)
    if passed:
        summary["median_us"] = {name: {shape: statistics.median(
            sample for row in rounds for sample in row["raw_result"]["shapes"][shape]["candidate"]["samples_us"])
                                      for shape in SHAPES} for name, rounds in results.items()}
        summary["expert_preplanned_median_us"] = {shape: statistics.median(
            sample for row in results[expert_name]
            for sample in row["raw_result"]["shapes"][shape]["expert_preplanned"]["samples_us"])
            for shape in SHAPES}
    atomic_json(root / "baseline-summary.json", summary)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="action", required=True)
    choices.add_parser("plan")
    prepare = choices.add_parser("prepare")
    for name in ("codex-home", "codex-bin-dir"):
        prepare.add_argument("--" + name, type=Path, required=True)
    for name in ("active-seconds", "wall-seconds"):
        prepare.add_argument("--" + name, type=int, required=True)
    prepare.add_argument("--model", default="gpt-6.2-sol")
    prepare.add_argument("--effort", default="high")
    baseline = choices.add_parser("baseline")
    baseline.add_argument("--flashinfer", type=Path, default=VENDOR / "flashinfer068")
    baseline.add_argument("--flashinfer-extras", type=Path, default=VENDOR / "flashinfer-extras")
    baseline.add_argument("--flashinfer-workspace", type=Path, default=VENDOR)
    baseline.add_argument("--tensor-cores", action="store_true")
    for command in (prepare, baseline):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--evaluator-python", type=Path, default=DEFAULT_PYTHON)
        command.add_argument("--worker-deps", type=Path, default=DEFAULT_DEPS)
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
