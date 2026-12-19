"""Fill free FYP search slots using the original GDN campaign and its frozen plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import threading
import time

import campaign as c
import queue_after_fyp as q
from shape_harness.storage import RunLock, atomic_json, read_json

ROOT = c.HERE / "runs"
LIMIT = 3


def occupied(view):
    # An unfinished or not-yet-launched FYP search reserves a slot. Never infer
    # process exit from a candidate, the budget, or an interim run_status.
    count = 0
    for key, row in view["jobs"].items():
        proc = row.get("search_process", {})
        if "finished_unix" not in proc:
            count += 1
        elif proc.get("resulting_status") not in {"awaiting_validation", *q.TERMINAL}:
            raise RuntimeError(f"Unresolved search exit for {key}")
    return count


def schedule(plan, submit, publish, queued):
    pending = list(plan["slot_order"])
    jobs = {}
    rows = {label: {"status": "queued"} for label in pending}
    while True:
        view, ready = q.predecessor()
        active = occupied(view)
        for label, job in jobs.items():
            if job.done() and rows[label]["status"] == "running":
                try:
                    result = job.result()
                    if result["status"] != "awaiting_validation":
                        raise RuntimeError(result["status"])
                    rows[label].update(status="awaiting_validation", finished_unix=time.time())
                except Exception as exc:
                    rows[label].update(status="needs_review", error=str(exc), finished_unix=time.time())
        running = sum(row["status"] == "running" for row in rows.values())
        phase = "search" if running else "waiting_slot"
        if pending and active + running < LIMIT:
            if c.transport_status()["ready"]:
                label = pending.pop(0)
                now = time.time()
                rows[label].update(status="running", dispatched_unix=now, wait_seconds=now - queued)
                jobs[label] = submit(label)
                running += 1
                phase = "search"
            else:
                phase = "waiting_transport"
        if not pending and not running:
            if any(row["status"] != "awaiting_validation" for row in rows.values()):
                publish("needs_review", branches=rows)
                raise RuntimeError("Incomplete GDN search; automatic retries disabled")
            phase = "waiting_fyp_finals"
        publish(phase, branches=rows, fyp_searches=active, reserved_search_slots=active + running,
                jobs={k: row["run_status"] for k, row in view["jobs"].items()},
                predecessor_status=view["status"])
        if phase == "waiting_fyp_finals" and ready:
            return
        time.sleep(1 if pending and active + running < LIMIT and phase == "search" else 10)


def prepare():
    ticket = read_json(q.QUEUE / "request.json")
    report = read_json(q.QUEUE / "rolling-preflight.json")
    plan = ticket["plan"]
    if (ticket["after"] != str(q.FINAL) or q.check_plan(report) != plan
            or q.check_plan(read_json(c.PREFLIGHT_REPORT)) != plan):
        raise RuntimeError("Frozen plan differs from queue or preflight")
    checkpoint = c.Checkpoint()
    config = c.validate_config(c.make_config(checkpoint), c.HERE)
    evaluator = config["evaluator"]
    if (evaluator["source_files_sha256"] != checkpoint.original["evaluator"]["source_files_sha256"]
            or evaluator["global_gpu_lock"] != str(q.GPU)
            or not plan["oracle_manifest_sha256"]
            or c.file_digest(c.ORACLE_MANIFEST) != plan["oracle_manifest_sha256"]):
        raise RuntimeError("Evaluator or reference cache inventory changed")
    config.update(checkpoint_oracle_manifest=str(c.ORACLE_MANIFEST),
                  checkpoint_oracle_sha256=plan["oracle_manifest_sha256"])
    return ticket, checkpoint, config


def follow():
    with RunLock(q.QUEUE / "watch.lock"):
        if ROOT.exists() or (q.QUEUE / "claimed").exists():
            raise RuntimeError("Existing GDN dispatch; do not repeat")
        ticket, checkpoint, config = prepare()
        plan = ticket["plan"]
        occupied(q.predecessor()[0])
        state = dict(pid=os.getpid(), mode="rolling", max_search_sessions=LIMIT,
                     queued_unix=ticket["queued_unix"], switched_unix=time.time(),
                     model=plan["model"], effort=plan["effort"], finals_after=str(q.FINAL))

        def publish(status, **fields):
            state.update(status=status, updated_unix=time.time(), **fields)
            atomic_json(q.QUEUE / "status.json", state)

        (q.QUEUE / "claimed").mkdir(exist_ok=False)
        try:
            atomic_json(q.QUEUE / "rolling-request.json", {**state, "plan": plan,
                        "scheduler_sha256": c.file_digest(c.HERE / "rolling.py")})
            with RunLock(ROOT / "campaign.lock"):
                if any((ROOT / x).exists() for x in ("campaign.json", "A", "B")):
                    raise RuntimeError("Concurrent dispatch")
                atomic_json(ROOT / "campaign.json", plan)
                cancel = threading.Event()
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="gdn-checkpoint") as pool:
                    def submit(label):
                        if c.campaign_plan(checkpoint) != plan:
                            raise RuntimeError("Plan changed while waiting for a slot")
                        return pool.submit(c.run_branch, label, ROOT, checkpoint, config, cancel)
                    schedule(plan, submit, publish, ticket["queued_unix"])
            # FYP owns this lease through its own finals. Do not take it in search.
            with q.DISPATCH.open("r+b") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                if not q.predecessor()[1] or c.campaign_plan(checkpoint) != plan:
                    raise RuntimeError("Final barrier or frozen campaign changed")
                publish("validating")
                c.launch(ROOT, checkpoint, plan, finalize_only=True)
                scores = read_json(ROOT / "validation/summary.json")["scores"]
                publish("complete" if all(v is not None for v in scores.values())
                        else "validation_requires_review", scores=scores)
        except Exception as exc:
            publish("needs_review", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        raise SystemExit("HISTORICAL_WSL required")
    if args.follow:
        follow()
    else:
        ticket, _, _ = prepare()
        print(ticket["plan"]["slot_order"], "FYP slots reserved:", occupied(q.predecessor()[0]))
