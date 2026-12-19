"""Check and populate the resident search cache for explicitly launched tasks."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
import time

from shape_harness.evaluation import _ProcessTree
from shape_harness.storage import atomic_json, read_json


MAX_PARALLEL_TASKS = 3


def _warm_command(task_id, config):
    evaluator = config["evaluator"]
    command = list(evaluator["command"])
    scripts = {"justgoal_evaluator_cached.py", "justgoal_evaluator_strict.py"}
    script_indices = [i for i, arg in enumerate(command) if Path(arg).name in scripts]
    if len(script_indices) != 1 or config["task"]["id"] != task_id:
        raise ValueError(f"Unexpected cache evaluator configuration for {task_id}")
    script = script_indices[0]
    command[script] = str(Path(command[script]).with_name("justgoal_cache_resident.py"))
    for option, placeholder in (("--candidate", "{candidate}"), ("--output", "{output}")):
        index = command.index(option)
        if command[index + 1:index + 2] != [placeholder]:
            raise ValueError(f"Unexpected {option} in the evaluator for {task_id}")
        del command[index:index + 2]
    mode = command.index("--mode") + 1
    if command[mode] != "evaluate":
        raise ValueError(f"Expected evaluate mode for {task_id}")
    command[mode] = "warm-cache"
    values = {"{shapes}": ",".join(config["task"]["shape_ids"]), "{phase}": "search",
              "{seeds}": ",".join(map(str, evaluator["search_seeds"]))}
    command = [values.get(arg, arg) for arg in command]
    if (command[command.index("--cache-phase") + 1] != "search"
            or any(re.search(r"\{[a-z_]+\}", arg) for arg in command)):
        raise ValueError(f"Unexpected search cache arguments for {task_id}")
    command.extend(("--resident-only", "--global-gpu-lock", evaluator["global_gpu_lock"]))
    return command


def _summary(output):
    for line in reversed(output.splitlines()):
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and isinstance(result.get("cache"), dict):
            return result
    raise ValueError("Cache warm-up did not report its results")


def _capture(process, started):
    stdout, _ = process.communicate()
    return process.returncode, stdout.decode("utf-8", errors="replace"), time.monotonic() - started


def _warm_group(configs, group, status, status_path):
    records = {}
    for task_id in group:
        records[task_id] = {"status": "running", "search_seeds": configs[task_id]["evaluator"]["search_seeds"],
                            "log": str(status_path.parent / f"{task_id}.log"),
                            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    status["tasks"].update(records)
    atomic_json(status_path, status)
    clocks, pending = {}, {}
    try:
        # Close process trees before awaiting monitor threads during cancellation.
        with ThreadPoolExecutor(max_workers=len(group)) as pool, ExitStack() as children:
            for task_id, record in records.items():
                child = children.enter_context(ExitStack())
                print(f"Check resident search cache for {task_id}", flush=True)
                clocks[task_id] = time.monotonic()
                log_path = Path(record["log"])
                log = child.enter_context(log_path.open("a", encoding="utf-8"))
                print(f"Resident search cache check at {record['started_at']}", file=log, flush=True)
                config = configs[task_id]
                command = _warm_command(task_id, config)
                tree = _ProcessTree(command, config["evaluator"].get("cwd"), subprocess.PIPE, stderr=log)
                child.callback(tree.close)
                pending[pool.submit(_capture, tree.proc, clocks[task_id])] = (task_id, log, child)
            for future in as_completed(pending):
                task_id, log, child = pending[future]
                record = records[task_id]
                status_code, stdout, elapsed = future.result()
                record.update(returncode=status_code, elapsed_seconds=elapsed)
                log.write(stdout)
                child.close()
                if status_code:
                    raise RuntimeError(f"Evaluator exited with status {status_code}")
                record.update(status="complete", result=_summary(stdout))
                atomic_json(status_path, status)
    except Exception as exc:
        record.update(status="failed", error=str(exc) or type(exc).__name__)
        raise RuntimeError(f"Search cache warm-up failed for {task_id}. See {record['log']}") from exc
    finally:
        now = time.monotonic()
        for task_id, record in records.items():
            record.setdefault("elapsed_seconds", now - clocks.get(task_id, now))
            if record["status"] == "running":
                record["status"] = "cancelled"
        atomic_json(status_path, status)


def warm_search_caches(runtime, configs, task_ids):
    """Refresh the requested tasks under the caller's batch lock."""
    tasks = dict.fromkeys(task_ids)
    if not tasks:
        return
    directory = Path(runtime) / "prewarm"
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "status.json"
    status = read_json(status_path) if status_path.exists() else {"tasks": {}}
    status["max_parallel_tasks"] = MAX_PARALLEL_TASKS
    task_iter = iter(tasks)
    while group := tuple(islice(task_iter, MAX_PARALLEL_TASKS)):
        _warm_group(configs, group, status, status_path)
