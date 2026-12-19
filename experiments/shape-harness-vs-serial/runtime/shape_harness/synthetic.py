"""Explicitly invented fixtures for exercising the real controller and IPC path.

These timings are NOT measurements, and this backend is NOT an LLM simulation
for comparing search effectiveness. It exists only for infrastructure tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .storage import atomic_json, read_json


class SyntheticEvaluator:
    def __init__(self, shapes):
        self.shapes = list(shapes)

    def queue_seconds(self):
        return 0.0

    def cancel(self):
        pass

    def reset_cancelled(self):
        pass

    def evaluate(self, source_dir, record_dir, *, phase="search"):
        data = read_json(Path(source_dir) / "synthetic.json")
        valid = data.get("correct", True) is True
        result = {"status": "ok" if valid else "incorrect", "all_pass": valid,
                  "latencies_us": data["latencies_us"] if valid else {},
                  "error": None if valid else "Synthetic correctness failure",
                  "queue_seconds": 0.0, "gpu_seconds": 0.0, "synthetic": True}
        atomic_json(Path(record_dir) / "synthetic-evaluation.json", {"phase": phase, **result})
        return result


class SyntheticBackend:
    def generate(self, request):
        began = time.monotonic()
        workspace = Path(request["workspace"])
        task = read_json(workspace / "task.json")
        # Fixed deterministic changes exercise admission/selection, not discovery.
        base_times = task.get("parent_performance_us", task["reference_us"])
        number = int(workspace.name[1:])
        latencies = {s: t * (0.88 if (i + number) % 2 == 0 else 1.03) for i, (s, t) in enumerate(base_times.items())}
        source = workspace / "candidate"
        atomic_json(source / "synthetic.json", {"latencies_us": latencies, "synthetic": True})
        (source / "candidate.py").write_text(f"# SYNTHETIC INFRASTRUCTURE FIXTURE {number}; not a GPU kernel.\ndef run(*args, **kwargs):\n    raise RuntimeError('synthetic fixture')\n", encoding="utf-8")
        trace_dir = Path(request["trace_dir"])
        trace_dir.mkdir(parents=True, exist_ok=False)
        invoked = subprocess.run([sys.executable, str(workspace / "evaluate.py")], cwd=workspace,
                                 capture_output=True, text=True, timeout=15,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        (trace_dir / "client.stdout").write_text(invoked.stdout, encoding="utf-8")
        (trace_dir / "client.stderr").write_text(invoked.stderr, encoding="utf-8")
        usage = {"input_tokens": 120, "cached_input_tokens": 20, "output_tokens": 40}
        return {"status": "completed", "usage": usage, "usage_known": True, "usage_complete": True,
                "thread_id": f"synthetic-{number}", "elapsed_seconds": time.monotonic() - began,
                "error": None, "synthetic": True}


def create_demo(directory: Path) -> Path:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    for name, times in (("balanced", [100, 100, 100]), ("small", [65, 140, 125]), ("large", [145, 75, 70])):
        source = directory / "seeds" / name
        source.mkdir(parents=True)
        (source / "candidate.py").write_text(f"# SYNTHETIC {name}; not an executable GPU implementation.\n", encoding="utf-8")
        atomic_json(source / "synthetic.json", {"latencies_us": dict(zip(["small", "medium", "large"], times)), "synthetic": True})
    config = {"version": 1,
              "task": {"id": "synthetic-infrastructure-demo", "description": "Synthetic controller fixture; no real operator or GPU data.",
                       "shape_ids": ["small", "medium", "large"], "reference_us": {"small": 100, "medium": 100, "large": 100}},
              "initial_candidates": [{"source_dir": f"seeds/{s}", "family_id": s} for s in ("balanced", "small", "large")],
              "initialization": {"generated_candidates": 1},
              "search": {"policy": "shape_softmax", "capacity": 4, "seed": 7},
              "agent": {"backend": "synthetic"}, "evaluator": {"kind": "synthetic"},
              "limits": {"max_tokens": 1000, "max_evaluations": 12, "max_agent_calls": 4,
                         "per_call_tokens": 250, "per_call_evaluations": 2,
                         "max_active_seconds": 60, "max_wall_seconds": 120, "per_call_seconds": 10},
              "validation": {"repetitions": 3}}
    path = directory / "config.json"
    atomic_json(path, config)
    return path
