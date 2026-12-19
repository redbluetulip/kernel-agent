"""One authorized GDN pair, after the retained FYP batch has finished validation."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import campaign
from shape_harness.storage import atomic_json, read_json

HERE = campaign.HERE
QUEUE = HERE / "queue"
LAB = Path("/path/to/runtime/experiments")
BATCH = LAB / "expert-baseline-comparison/batch"
SOURCE = BATCH / "attempts/20261212T034758Z-ce244573"
FINAL = SOURCE.with_name(SOURCE.name + "-goal-kda-final")
DISPATCH = LAB / "open-kernel-agents/.atrex-kda-r1-dispatch.lock"
GPU = LAB / "local-justgoal-fixed-eval-20261103/gpu.lock"
KEEP = {"kda-gdn_fwd", "goal-dsa_decode_fwd", "kda-dsa_decode_fwd",
        "goal-moe_fp8_fwd", "kda-moe_fp8_fwd"}
TERMINAL = {"complete", "validation_failed", "no_qualified_candidate",
            "no_qualified_baseline", "no_valid_candidate", "implementation_blocked"}


def gate(view):
    if set(view["jobs"]) != KEEP or view["gpu_lock"] != str(GPU):
        raise RuntimeError("Changed predecessor scope or GPU lock")
    if view["operational_errors"] or view["status"] == "interrupted":
        raise RuntimeError("Predecessor interrupted or reported operational errors")
    if view["attempt"] == str(SOURCE) and view["status"] in {"search", "failed"}:
        # The withdrawn Atrex jobs cause a transient 'failed' at the handoff.
        if time.time() - view["updated_unix"] > 600:
            raise RuntimeError("Stale search dispatcher")
        return False
    if view["attempt"] != str(FINAL) or view["source_attempt"] != str(SOURCE):
        raise RuntimeError("Unexpected predecessor attempt")
    if view["status"] in {"starting", "final"} and time.time() - view["updated_unix"] <= 600:
        return False
    if view["status"] != "complete":
        raise RuntimeError("Final dispatcher failed or stopped publishing")
    for key, row in view["jobs"].items():
        result = row["run_status"]
        proc = row.get("final_process") or row["search_process"]
        if (result not in TERMINAL or proc.get("resulting_status") != result
                or "finished_unix" not in proc):
            raise RuntimeError(f"Unresolved predecessor: {key}")
    return True


def predecessor():
    view = read_json(BATCH / "goal-kda/status.json")
    if not gate(view):
        return view, False
    if any(read_json(path / "status.json") != view for path in (BATCH, FINAL)):
        raise RuntimeError("Final batch records disagree")
    return view, True


def check_plan(report):
    plan = report["plan"]
    if (report["status"] != "ready" or plan["model"] != "gpt-6.1-sol"
            or plan["effort"] != "high" or plan["checkpoint"] != "e000019"
            or plan["max_active_seconds_per_branch"] != 14400
            or plan["global_gpu_lock"] != str(GPU)
            or plan != campaign.campaign_plan(campaign.Checkpoint())):
        raise RuntimeError("Preflight and requested Sol high campaign differ")
    return plan


def dispatch(plan, lease, publish):
    if not predecessor()[1]:
        raise RuntimeError("Predecessor no longer complete")
    publish("preflight")
    fresh = QUEUE / "handoff-preflight.json"
    with (QUEUE / "preflight.log").open("ab") as log:
        subprocess.run([sys.executable, "-B", "preflight.py", "--output", str(fresh)],
                       cwd=HERE, check=True, timeout=900, stdout=log, stderr=subprocess.STDOUT)
    if check_plan(read_json(fresh)) != plan or read_json(campaign.PREFLIGHT_REPORT)["plan"] != plan:
        raise RuntimeError("Plan changed while queued")
    if not predecessor()[1] or (HERE / "runs").exists():
        raise RuntimeError("Predecessor changed or campaign already exists")
    # Reserve once before any model call. A partial dispatch needs explicit review.
    (QUEUE / "claimed").mkdir(exist_ok=False)
    publish("launching", dispatched_unix=time.time())
    with (QUEUE / "campaign.log").open("xb") as log:
        with subprocess.Popen(["/bin/bash", "launch.sh", "--execute"], cwd=HERE,
                              pass_fds=(lease.fileno(),), stdin=subprocess.DEVNULL,
                              stdout=log, stderr=subprocess.STDOUT) as child:
            while child.poll() is None:
                publish("running", campaign_pid=child.pid)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            if child.returncode:
                raise RuntimeError(f"Campaign exit {child.returncode}, inspect queue/campaign.log")
    summary = read_json(HERE / "runs/validation/summary.json")
    publish("complete" if all(v is not None for v in summary["scores"].values())
            else "validation_requires_review", scores=summary["scores"])


def follow():
    QUEUE.mkdir(exist_ok=True)
    with (QUEUE / "watch.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (QUEUE / "claimed").exists() or (HERE / "runs").exists():
            raise RuntimeError("Already dispatched, no automatic recovery")
        request = QUEUE / "request.json"
        if not request.exists():
            atomic_json(request, {"queued_unix": time.time(), "after": str(FINAL),
                                  "plan": check_plan(read_json(campaign.PREFLIGHT_REPORT))})
        ticket = read_json(request)
        state = {"pid": os.getpid(), "queued_unix": ticket["queued_unix"], "after": ticket["after"],
                 "model": ticket["plan"]["model"], "effort": ticket["plan"]["effort"]}

        def publish(status, **kwargs):
            state.update(status=status, updated_unix=time.time(), **kwargs)
            state["wait_seconds"] = round(state.get("dispatched_unix", state["updated_unix"]) - state["queued_unix"])
            atomic_json(QUEUE / "status.json", state)

        try:
            if ticket["after"] != str(FINAL) or ticket["plan"] != check_plan(read_json(campaign.PREFLIGHT_REPORT)):
                raise RuntimeError("Queue request changed")
            while True:
                view, ready = predecessor()
                publish("waiting_dispatch_lock" if ready else "waiting_predecessor",
                        predecessor_status=view["status"],
                        jobs={k: v["run_status"] for k, v in view["jobs"].items()})
                if ready:
                    with DISPATCH.open("r+b") as lease:
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pass
                        else:
                            if campaign.transport_status()["ready"]:
                                return dispatch(ticket["plan"], lease, publish)
                            publish("waiting_transport")
                time.sleep(30)
        except Exception as exc:
            publish("needs_review" if (QUEUE / "claimed").exists() else "blocked", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", required=True)
    parser.parse_args()
    if os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        raise SystemExit("HISTORICAL_WSL required")
    follow()
