"""Dispatch the six Atrex/KDA r1 searches, then run eligible final validations."""
if __name__ == "__main__":
    raise SystemExit("Archived experiment. Live deployment is not included. See experiments/SCRIPTS.md.")


import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid


LAB = Path("/path/to/runtime")
PROJECT = LAB / "experiments/open-kernel-agents"
DEFAULT_BATCH = PROJECT / "atrex-kda-r1-batch"
GPU_LOCK = LAB / "experiments/local-justgoal-fixed-eval-20261103/gpu.lock"
ORDER = (
    ("atrex", "dsa_decode_fwd"), ("kda", "gdn_fwd"), ("atrex", "moe_fp8_fwd"),
    ("kda", "dsa_decode_fwd"), ("atrex", "gdn_fwd"), ("kda", "moe_fp8_fwd"),
)
NO_CANDIDATE = {"no_qualified_candidate", "no_qualified_baseline", "no_valid_candidate", "implementation_blocked"}
TERMINAL = {"complete", "validation_failed", *NO_CANDIDATE}
ACTIVE = {"search", "search_running", "final_validation", "validating", "running"}


@dataclass(frozen=True)
class Job:
    framework: str
    task: str
    project: Path = PROJECT
    configuration: Path | None = None

    def config(self):
        if self.configuration is None:
            return None
        return json.loads(self.configuration.read_text(encoding="utf-8"))

    @property
    def key(self):
        if self.configuration:
            return self.configuration.stem
        return f"{self.framework}-{self.task}-r1"

    @property
    def directory(self):
        if self.configuration:
            return Path(self.config()["run_dir"])
        return self.project / self.framework / "runs" / self.task / "r1"

    def command(self, phase):
        if self.configuration:
            return self.config()[f"{phase}_command"]
        launch = (self.project / self.framework / "launch.py").as_posix()
        if self.framework == "atrex":
            args = ["--launch", "--search-only"] if phase == "search" else ["--finalize"]
            return [(LAB / "venv/bin/python").as_posix(), "-B", launch, self.task, "--run-id", "r1", *args]
        action = "run" if phase == "search" else "validate"
        return ["/usr/bin/python3", "-B", launch, action, "--task", self.task, "--run-id", "r1", "--launch"]

    def state(self):
        path = self.directory / "state.json"
        if not path.is_file():
            return {"status": "partial" if self.directory.exists() else "new"}
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state.get("status"), str):
                raise ValueError("Missing run status")
            if state["status"] in {"complete", "validation_failed"}:
                result = json.loads((self.directory / "final.json").read_text(encoding="utf-8"))
                if self.framework == "atrex":
                    consistent = result.get("status") == state["status"] and len(result.get("evaluation_ids", [])) == 3
                elif self.framework == "kda":
                    consistent = (result.get("all_final_repetitions_pass") is (state["status"] == "complete")
                                  and len(result.get("results", [])) == 3)
                else:
                    consistent = (result.get("all_final_repetitions_pass") is (state["status"] == "complete")
                                  and len(state.get("validation", [])) == 3)
                if not consistent:
                    raise ValueError("Final verdict differs from the run status")
            return state
        except (OSError, AttributeError, ValueError) as error:
            return {"status": "invalid_state", "error": str(error)}

    def progress(self):
        state = self.state()
        clock = self.directory / "budget.json" if self.framework == "atrex" else self.directory / "state.json"
        try:
            budget = json.loads(clock.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            budget = {}
        if not isinstance(budget, dict):
            budget = {}
        active = budget.get("search_active_seconds", budget.get("active_seconds"))
        queue = budget.get("search_queue_seconds", budget.get("queue_seconds"))
        timing = {}
        if self.configuration:
            search_gpu = final_gpu = final_queue = 0.0
            if self.framework == "atrex":
                records = ((path, json.loads(path.with_name("submission.json").read_text())["phase"])
                           for path in self.directory.glob("evaluations/*/adapter.json"))
            elif self.framework == "kda":
                records = ((path, "final" if "validation" in path.relative_to(self.directory).parts else "search")
                           for path in (*self.directory.glob("measurements/*/normalized.json"),
                                        *self.directory.glob("validation/*/*/normalized.json")))
            else:
                def goal_records():
                    for path in self.directory.glob("evaluations/*/normalized.json"):
                        invocation = path.with_name("invocation.json")
                        if invocation.is_file():
                            yield path, json.loads(invocation.read_text(encoding="utf-8"))["phase"]
                    for kind in ("checks", "profiles"):
                        for path in self.directory.glob(f"{kind}/*/normalized.json"):
                            yield path, "search"
                records = goal_records()
            for path, phase in records:
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue   # Live child may still be writing the evidence file.
                if phase == "final":
                    final_gpu += record.get("gpu_seconds", 0)
                    final_queue += record.get("queue_seconds", 0)
                else:
                    search_gpu += record.get("gpu_seconds", 0)
            timing = {"search_gpu_lock_held_seconds": search_gpu,
                      "final_gpu_lock_held_seconds": final_gpu, "final_queue_seconds": final_queue}
        return {"run_status": state["status"], "budget_path": clock.as_posix(),
                "active_search_seconds": active, "search_queue_seconds": queue,
                "stop_reason": state.get("stop_reason", state.get("reason")),
                "ran_full_budget": active is not None and active >= (self.config()["active_seconds"] if self.configuration else 7200),
                **timing}


def atomic_json(path, value):
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def plan(jobs, batch_dir):
    return {"batch_dir": batch_dir.as_posix(), "max_active_searches": 3, "final_workers": 1,
            "final_barrier": "all_searches_resolved", "gpu_lock": GPU_LOCK.as_posix(),
            "jobs": {job.key: {"search": job.command("search"), "final": job.command("final"),
                               "run_dir": job.directory.as_posix(),
                               **({"configuration": job.config()} if job.configuration else {}), **job.progress()} for job in jobs}}


class Batch:
    def __init__(self, jobs, batch_dir, attempt, descriptor):
        self.jobs = jobs
        self.batch_dir = batch_dir
        self.attempt = attempt
        self.descriptor = descriptor
        self.state = {**plan(jobs, batch_dir), "attempt": str(attempt), "pid": os.getpid(),
                      "status": "starting", "started_unix": time.time(), "operational_errors": {}}
        self.active = {}
        self.stopping = False

    def publish(self, event=None, **details):
        if event:
            with (self.attempt / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"at": time.time(), "event": event, **details}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        for job in self.jobs:
            self.state["jobs"][job.key].update(job.progress())
        self.state["updated_unix"] = time.time()
        atomic_json(self.attempt / "status.json", self.state)
        atomic_json(self.batch_dir / "status.json", self.state)

    def fail(self, job, phase, reason):
        self.state["operational_errors"][job.key] = {"phase": phase, "error": reason}
        self.publish("job_error", job=job.key, phase=phase, error=reason)

    def launch(self, job, phase):
        log = self.attempt / f"{job.key}.{phase}.log"
        try:
            with log.open("xb") as stream:
                cwd = job.config()["cwd"] if job.configuration else job.project / job.framework
                process = subprocess.Popen(job.command(phase), cwd=cwd,
                                           stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                           start_new_session=True, pass_fds=(self.descriptor,))
        except OSError as error:
            self.fail(job, phase, str(error))
            return
        self.active[job] = process
        self.state["jobs"][job.key][phase + "_process"] = {"pid": process.pid, "log": str(log),
                                                           "started_unix": time.time()}
        self.publish("job_started", job=job.key, phase=phase, pid=process.pid)

    def phase(self, phase, jobs, workers):
        pending = list(jobs)
        self.state["status"] = phase
        self.publish("phase_started", phase=phase)
        last_update = time.monotonic()
        while (pending or self.active) and not self.stopping:
            while pending and len(self.active) < workers and not self.stopping:
                self.launch(pending.pop(0), phase)
            for job, process in tuple(self.active.items()):
                code = process.poll()
                if code is None:
                    continue
                del self.active[job]
                status = job.state()["status"]
                record = self.state["jobs"][job.key][phase + "_process"]
                record.update(returncode=code, finished_unix=time.time(), resulting_status=status)
                allowed = {"awaiting_validation", *NO_CANDIDATE} if phase == "search" else TERMINAL
                if status not in allowed or (code != 0 and not (code == 1 and status in TERMINAL - {"complete"})):
                    self.fail(job, phase, f"Exit {code} with run state {status}")
                else:
                    self.publish("job_finished", job=job.key, phase=phase, returncode=code, run_status=status)
            if time.monotonic() - last_update >= 10:
                self.publish()
                last_update = time.monotonic()
            if pending or self.active:
                time.sleep(0.25)

    def drain(self):
        for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            live = [proc for proc in self.active.values() if proc.poll() is None]
            if not live:
                break
            for proc in live:
                try:
                    if sig == signal.SIGINT:
                        proc.send_signal(sig)  # Let each supervisor stop its worker tree and save state.
                    else:
                        os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + timeout
            while any(proc.poll() is None for proc in live) and time.monotonic() < deadline:
                time.sleep(0.1)
        self.publish("children_drained", survivors=[p.pid for p in self.active.values() if p.poll() is None])

    def run(self):
        dispositions = {job: job.state()["status"] for job in self.jobs}
        for job, status in dispositions.items():
            if status not in {"new", "awaiting_validation", *TERMINAL}:
                self.fail(job, "preflight", f"Existing {status} run requires explicit recovery")
        if not (set(dispositions.values()) & ACTIVE):
            self.phase("search", [job for job in self.jobs if dispositions[job] == "new"], 3)
        if self.stopping:
            return 130
        if self.state["operational_errors"]:
            return 1
        self.phase("final", [job for job in self.jobs if job.state()["status"] == "awaiting_validation"], 1)
        return 130 if self.stopping else int(bool(self.state["operational_errors"]))


def execute(jobs, batch_dir, project):
    import fcntl

    # Fixed across output locations. Children inherit the same file description
    # so a killed dispatcher cannot permit a new batch while they are active.
    with (project / ".atrex-kda-r1-dispatch.lock").open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Atrex/KDA r1 dispatcher is active") from error
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        attempt = batch_dir / "attempts" / f"{stamp}-{uuid.uuid4().hex[:8]}"
        attempt.mkdir(parents=True, exist_ok=False)
        batch = Batch(jobs, batch_dir, attempt, lease.fileno())

        def stop(_signum, _frame):
            batch.stopping = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        batch.publish("batch_started")
        print(attempt, flush=True)
        code = 1
        try:
            code = batch.run()
        finally:
            if batch.active:
                batch.drain()
            batch.state["status"] = {0: "complete", 130: "interrupted"}.get(code, "failed")
            batch.publish("batch_finished", returncode=code)
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Dispatch the fixed r1 batch")
    parser.add_argument("--batch-dir", type=Path, default=DEFAULT_BATCH, help="Absolute status and log directory")
    parser.add_argument("--manifest", type=Path, help="Prepared FYP 3.1 manifest; default selects historical r1")
    args = parser.parse_args()
    if args.execute and not args.batch_dir.is_absolute():
        parser.error("--batch-dir must be absolute")
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        release = json.loads((args.manifest.parent / manifest["release"]).read_text(encoding="utf-8"))
        jobs = tuple(Job(item["framework"], item["task"], configuration=args.manifest.parent / item["config"])
                     for item in manifest["jobs"])
        expected = {*ORDER, ("goal", "dsa_decode_fwd"), ("goal", "moe_fp8_fwd")}
        if len(jobs) != len(expected) or {(j.framework, j.task) for j in jobs} != expected:
            parser.error("FYP manifest must contain exactly the eight fresh cells")
        if len({j.directory for j in jobs}) != len(jobs) or any(
            (j.config()["framework"], j.config()["task"], j.config()["active_seconds"],
             j.config()["model"], j.config()["effort"], j.config()["gpu_lock"])
            != (j.framework, j.task, 21600, release["model"], release["effort"], GPU_LOCK.as_posix())
            for j in jobs
        ):
            parser.error("FYP manifest has inconsistent task, model, budget, lock or output directories")
        if args.batch_dir == DEFAULT_BATCH:
            args.batch_dir = LAB / "experiments/expert-baseline-comparison/batch"
    else:
        jobs = tuple(Job(*item) for item in ORDER)
    if not args.execute:
        print(json.dumps(plan(jobs, args.batch_dir), indent=2))
        return 0
    if os.name != "posix" or os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        parser.error("Execution requires the existing HISTORICAL_WSL deployment")
    if not GPU_LOCK.is_file() or any(not (Path(job.config()["cwd"]) if job.configuration
                                          else PROJECT / job.framework).is_dir() for job in jobs):
        parser.error("The existing global GPU lock and installed launch directories must be present")
    try:
        return execute(jobs, args.batch_dir, PROJECT)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
