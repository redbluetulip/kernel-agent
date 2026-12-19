"""Build a Standalone configuration from the frozen GDN A/B workload contract."""

import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from standalone import HERE, validate
from shape_harness.storage import read_json

FROZEN = HERE / "fixtures" / "gdn_task.json"


def public_task():
    previous = read_json(FROZEN)["task"]
    task = {key: previous[key] for key in (
        "id", "name", "axes", "constraints", "inputs", "outputs", "shape_ids", "shape_set",
    )}
    task.update(
        description=(
            "Variable-length Gated Delta Net prefill with Qwen3-Next GVA and k-last state. "
            "For each sequence, start from its supplied state S[H,V,K], or zero if absent. "
            "An empty sequence returns zero state. Query/key head j serves value heads 2j and 2j+1. "
            "For each token and value head, let g = exp(-exp(A_log) * softplus(a + dt_bias)), "
            "beta = sigmoid(b), D = g*S, and S = D + outer(beta*(v - D@k), k). "
            "The token output is scale*(S@q). Return output then the terminal state for each sequence. "
            "Use 1/sqrt(head_size) when scale is absent or zero. The input and state layout is specified below."
        ),
        signature="candidate/candidate.py: run(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale) -> (output, new_state)",
        hardware="NVIDIA GeForce RTX 4060 Laptop GPU, SM 8.9, 8 GiB",
        correctness={
            "bfloat16": {"atol": 0.01, "rtol": 0.02},
            "float32": {"atol": 0.0002, "rtol": 0.002},
            "requirements": "Preserve all inputs. Match output shape, dtype and device. Implement the main computation in Triton or custom CUDA. PyTorch allocation and host launch setup are allowed.",
        },
        performance={
            "target_geomean_speedup": 1.2, "target_min_shape_speedup": 1.0,
            "benchmark": "Median of 20 cold-cache CUDA event samples per workload. Shape latency is the geometric mean of its workload medians. The score is the equally weighted geometric mean of Shape speedups against frozen qualification latencies.",
        },
        workload_ids=previous["workloads"],
        selection={"metric": "weighted_geomean_speedup", "weights": previous["weights"],
                   "reference_us": previous["reference_us"]},
    )
    return task


def cpu_config(budget, scenario):
    fixtures = HERE / "fixtures"
    return {
        "task": public_task(), "budget": budget, "evidence_kind": "cpu_fixture",
        "agent": {"model": "fixture-model", "effort": "low",
                  "command": [sys.executable, "-u", str(fixtures / "fake_codex.py"), scenario]},
        "evaluator": {
            "global_gpu_lock": str(fixtures / "fixture.lock"),
            "command": [sys.executable, str(fixtures / "fake_gpu.py"), "--mode", "evaluate",
                        "--candidate", "{candidate}", "--shapes", "{shapes}", "--seeds", "{seeds}",
                        "--output", "{output}", "--phase", "{phase}"],
            "quick_check": True, "timeout_seconds": 10, "queue_timeout_seconds": 30,
            "search_seeds": [0, 1], "final_seeds": [101, 102],
            "profile": {"ncu": sys.executable, "launch_cap": 8, "capture": "evaluator"},
            "profile_capture_seed": 0,
        },
    }


def fixture_ncu(output):
    script = HERE / "fixtures" / "fake_ncu.py"
    if os.name == "nt":
        launcher = output.with_suffix(".ncu-fixture.cmd")
        command = f'@"{sys.executable}" "{script}" %*\n'
    else:
        launcher = output.with_suffix(".ncu-fixture.sh")
        command = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    with launcher.open("x", encoding="utf-8") as stream:
        stream.write(command)
    if os.name != "nt":
        launcher.chmod(0o700)
    return str(launcher.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--active-seconds", type=float, required=True)
    parser.add_argument("--wall-seconds", type=float, required=True)
    parser.add_argument("--noncached-tokens", type=int, required=True)
    parser.add_argument("--fixture", required=True, choices=["scratch", "history", "none", "final-fail", "incomplete", "token-limit", "planner"])
    parser.add_argument("--planner", choices=("p0", "p1"), help="Enable the Planner workflow")
    args = parser.parse_args()
    budget = {"active_seconds": args.active_seconds, "wall_seconds": args.wall_seconds,
              "noncached_tokens": args.noncached_tokens}
    if args.planner and args.fixture != "planner":
        parser.error("Use --fixture planner with --planner")
    config = cpu_config(budget, args.fixture)
    config["evaluator"]["global_gpu_lock"] = str(args.output.resolve().parent / "fixture-gpu.lock")
    config["evaluator"]["profile"]["ncu"] = fixture_ncu(args.output)
    if args.planner or args.fixture == "planner":
        config["planner"] = {"mode": args.planner or "p0", "proposer_count": 2, "max_workers": 2}
    validate(config)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
