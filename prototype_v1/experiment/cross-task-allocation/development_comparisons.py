"""Run the four frozen GDN/DSA V1/V2 comparisons alongside the MoE search."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import time

import run as batch
from archive_store import utc_now
from cache_warmup import warm_search_caches
from experience_evolution import retrieve


TASKS = ("gdn_fwd", "dsa_decode_fwd")
MOE = "moe_fp8_fwd-v1-moe-scope"


def prepare_jobs(runtime, frozen):
    store = runtime / "learning-store"
    versions = {
        "v1": batch.read_json(runtime / f"{MOE}-plan.json")["learning_version"],
        "v2": batch.read_json(runtime / "learning/learn-v2/learning-result.json")["version"],
    }
    artifacts = {label: batch.LearningStore(store, kind).read(versions[label])
                 for label, kind in batch.HOLDOUT_MODES.items()}
    jobs, records = [], {}
    for task in TASKS:
        for label, kind in batch.HOLDOUT_MODES.items():
            config = deepcopy(frozen["configs"][task])
            config["planner"]["extension"].update(allocation_mode=kind, learning_store=str(store),
                                                   learning_version=versions[label])
            name = f"{task}-{label}"
            config_path = runtime / "configs" / f"{name}.json"
            run_path = runtime / "runs" / name
            batch.frozen_write(config_path, config)
            argv = [sys.executable, "-B", str(batch.PROTOTYPE / "standalone.py"), "--live",
                    "--config", str(config_path), "--run-dir", str(run_path)]
            record = {"task": task, "condition": label, "learning_version": versions[label],
                      "config": str(config_path), "config_sha256": batch.canonical_hash(config),
                      "run": str(run_path)}
            if kind == "experience":
                projection = retrieve(artifacts[label]["payload"], task_family=task,
                                      hardware=str(config["task"]["hardware"]))
                record["eligible_experiences"] = projection["eligible_count"]
            records[name] = record
            jobs.append((name, run_path, argv))
    return jobs, records


def moe_running(runtime):
    lock = runtime / "runs" / MOE / "controller.lock"
    if not lock.is_file():
        return False
    try:
        with batch.RunLock(lock):
            return False
    except RuntimeError:
        return True


def dispatch(runtime, jobs, records, frozen):
    max_runs = frozen["settings"]["parallel_runs"]
    queue_time = time.monotonic()
    status = {"queued_at": utc_now(), "max_parallel_runs": max_runs,
              "shares_capacity_with": MOE, "comparisons": records}
    pending = deque()
    for job in jobs:
        name, path, _ = job
        if batch.completed(path):
            records[name]["status"] = "complete"
        elif path.exists():
            records[name]["status"] = "needs_explicit_resume"
        else:
            records[name]["status"] = "queued"
            pending.append(job)

    def save():
        batch.atomic_json(runtime / "development-comparisons.json", status)
        batch.atomic_json(batch.BATCH / "analysis/development-comparisons.json", status)

    save()
    if pending:
        warm_search_caches(runtime, frozen["configs"], {records[job[0]]["task"]: None for job in pending})
    running = {}
    with ThreadPoolExecutor(max_workers=max_runs) as pool:
        while pending or running:
            occupied = int(moe_running(runtime)) if pending else 0
            while pending and len(running) + occupied < max_runs:
                job = pending.popleft()
                name = job[0]
                records[name].update(status="running", admitted_at=utc_now(),
                                     queue_seconds=round(time.monotonic() - queue_time, 1))
                running[pool.submit(batch.launch_job, runtime, job)] = name
                save()
            if not running:
                continue
            done, _ = wait(running, timeout=5 if pending else None, return_when=FIRST_COMPLETED)
            for future in done:
                name = running.pop(future)
                result = future.result()
                records[name].update(status="complete" if result == 0 else "failed",
                                     ended_at=utc_now(), returncode=result)
                save()
    return int(any(row["status"] != "complete" for row in records.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, default=batch.DEFAULT_RUNTIME)
    args = parser.parse_args()
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        parser.error("Live comparisons require HISTORICAL_WSL")
    runtime = args.runtime_root.resolve()
    with batch.RunLock(runtime / "development-comparisons.lock"):
        frozen = batch.verify_inputs(runtime)
        batch.use_frozen_gpu_environment()
        jobs, records = prepare_jobs(runtime, frozen)
        try:
            return dispatch(runtime, jobs, records, frozen)
        finally:
            subprocess.run([sys.executable, "-B", str(batch.BATCH / "report.py"), "--runtime-root", str(runtime)],
                           check=False)


if __name__ == "__main__":
    raise SystemExit(main())
