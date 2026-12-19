"""CPU supervisor. Real kernels run only in an explicit isolated Linux subprocess."""
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .config import ROOT
from .environment import mock_environment
from .experiment_logger import file_hash, read_json, write_json
from .harness_adapter import contract_check


def objective(per_shape, task, field="candidate_ms"):
    selected = [s for s in task["shapes"] if s["id"] in per_shape]
    weight = sum(s["weight"] for s in selected)
    return sum(s["weight"] * per_shape[s["id"]][field] for s in selected) / weight


def mock_evaluation(task, candidate, parent, ev, subset=None):
    # Deterministic synthetic fixtures test data plumbing only. Never scientific observations.
    ch, ph = file_hash(candidate), file_hash(parent)
    rank = int(ch[:6], 16) % 101
    parent_rank = int(ph[:6], 16) % 101
    rows = {}
    for idx, shape in enumerate(task["shapes"]):
        sid = shape["id"]
        if subset and sid not in subset:
            continue
        base = (idx + 1) * 0.1
        c = base * (1 + rank / 100)
        p = base * (1 + parent_rank / 100)
        rows[sid] = {"candidate_ms": c, "parent_ms": p,
                     "candidate_block_medians_ms": [c] * ev["blocks"], "parent_block_medians_ms": [p] * ev["blocks"],
                     "candidate_raw_ms": [[c] * ev["trials_per_block"] for _ in range(ev["blocks"])],
                     "parent_raw_ms": [[p] * ev["trials_per_block"] for _ in range(ev["blocks"])]}
    cobj, pobj = objective(rows, task), objective(rows, task, "parent_ms")
    return {"status": "success", "synthetic": True, "correctness": True, "per_shape": rows,
            "candidate_objective_ms": cobj, "parent_objective_ms": pobj, "speedup": pobj/cobj,
            "candidate_sha256": ch, "parent_sha256": ph, "environment": mock_environment(),
            "wall_seconds": 0, "gpu_timed_ms": 0, "gpu_total_time": None,
            "clear_l2_cache": ev["clear_l2_cache"], "note": "SYNTHETIC TEST DATA; DO NOT INTERPRET"}


def evaluate(cfg, task_id, candidate, parent, output, mock=False, subset=None, seed=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    task, ev = cfg["tasks"][task_id], cfg["experiment"]["evaluation"]
    if mock:
        result = mock_evaluation(task, candidate, parent, ev, subset)
        write_json(output / "evaluation.json", result)
        return result
    start = time.monotonic()
    try:
        contract_check(Path(candidate).read_text(encoding="utf-8"))
    except (ValueError, SyntaxError) as exc:
        result = {"status": "candidate_failure", "failure": "syntax_or_contract", "detail": str(exc),
                  "correctness": False, "wall_seconds": time.monotonic()-start}
        write_json(output / "evaluation.json", result)
        return result
    request = {"task_id": task_id, "task": task, "evaluation": ev, "subset": subset, "seed": seed,
               "candidate": str(Path(candidate).resolve()), "parent": str(Path(parent).resolve()),
               "harness_root": cfg["experiment"]["harness_root"], "output": str(output.resolve())}
    write_json(output / "request.json", request)
    # Give no provider secrets to candidate subprocesses. Not an OS security boundary.
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env.pop(cfg["model"]["api_key_env"], None)
    env["PYTHONUNBUFFERED"] = "1"
    result_path = output / "worker_result.json"
    # Remove only previous derived result; requests/code remain saved for retry audit.
    if result_path.exists():
        result_path.unlink()
    with (output / "worker.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-m", "src.gpu_worker", str(output.resolve() / "request.json")],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=(os.name == "posix"))
        try:
            proc.wait(timeout=ev["timeout_seconds"])
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise  # Leave the durable state at evaluating; resume the SAME saved code.
            stage = read_json(output / "stage.json") if (output / "stage.json").exists() else {"phase": "setup"}
            candidate_stage = stage.get("owner") == "candidate"
            result = {"status": "candidate_failure" if candidate_stage else "infrastructure_failure",
                      "failure": "timeout_or_interruption", "stage": stage, "correctness": False if candidate_stage else None}
        else:
            result = read_json(result_path) if result_path.exists() else {
                "status": "infrastructure_failure", "failure": "worker_crash", "returncode": proc.returncode}
    result["wall_seconds"] = time.monotonic() - start
    result["candidate_sha256"], result["parent_sha256"] = file_hash(candidate), file_hash(parent)
    write_json(output / "evaluation.json", result)
    return result
