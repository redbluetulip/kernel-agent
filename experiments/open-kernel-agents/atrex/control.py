"""Run-local budget, immutable source receipts and the tool transport."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import threading
import time
import uuid


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@contextmanager
def lease(paths):
    for path in paths:
        with path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield path
            return
    raise RuntimeError("No scheduling slot is available")


class Clock:
    def __init__(self, run, limit, *, now=time.monotonic):
        self.path = run / "budget.json"
        previous = read(self.path) if self.path.exists() else {}
        self.old_wall = previous.get("wall_seconds", 0.0)
        self.old_queue = previous.get("queue_seconds", 0.0)
        self.now = now
        self.start = now()
        self.queue_at = None
        self.queue_total = self.old_queue
        self.limit = limit
        self.lock = threading.RLock()
        self.frozen = None

    def queue(self, waiting, at):
        with self.lock:
            if waiting and self.queue_at is None:
                self.queue_at = max(self.start, at)
            elif not waiting and self.queue_at is not None:
                self.queue_total += max(0.0, at - self.queue_at)
                self.queue_at = None
            self.checkpoint()

    def state(self):
        with self.lock:
            if self.frozen is not None:
                return dict(self.frozen)
            now = self.now()
            wall = self.old_wall + max(0.0, now - self.start)
            queue = self.queue_total + (max(0.0, now - self.queue_at) if self.queue_at is not None else 0.0)
            return dict(mode="time_only", limit_seconds=self.limit, wall_seconds=wall,
                        queue_seconds=queue, active_seconds=max(0.0, wall - queue), queue_open=self.queue_at is not None)

    def expired(self):
        return self.state()["active_seconds"] >= self.limit

    def freeze(self, *, previous=False):
        with self.lock:
            self.frozen = read(self.path) if previous else self.state()

    def checkpoint(self):
        with self.lock:
            state = self.state()
            write(self.path, state)
            return state


SOURCE_SUFFIXES = frozenset({".py", ".cu", ".cuh", ".cpp", ".cc", ".c", ".h", ".hpp"})
RUNTIME_DIRS = frozenset({"reference", "reference-projects", "memory", "tools", "gpu-wiki", "profiling", "profiles", "skills", "__pycache__", "episode_archive"})
RUNTIME_FILES = frozenset({"reference.py", "input.py", "test_kernel.py", "profile_driver.py"})


def own_source(name):
    path = Path(name)
    return (not path.is_absolute() and path.suffix in SOURCE_SUFFIXES and path.name not in RUNTIME_FILES
            and path.parts[0] != "candidates"  # Native history, never part of the evaluator bundle.
            and not any(part.startswith(".") or part in RUNTIME_DIRS for part in path.parts))


def git(workspace, *args):
    return subprocess.run(["git", "-C", str(workspace), *args], capture_output=True, check=True).stdout


def bundle(workspace, revision=None):
    files = {}
    if revision:
        for entry in git(workspace, "ls-tree", "-rz", revision).split(b"\0"):
            if not entry:
                continue
            identity, name = entry.split(b"\t", 1)
            mode, kind, blob = identity.decode().split()
            name = os.fsdecode(name)
            if own_source(name) and kind == "blob" and mode in {"100644", "100755"}:
                files[name] = git(workspace, "cat-file", "blob", blob)
    else:
        for directory, children, names, fd in os.fwalk(workspace, follow_symlinks=False):
            children[:] = [name for name in children if not name.startswith(".") and name not in RUNTIME_DIRS]
            for name in names:
                relative = (Path(directory) / name).relative_to(workspace).as_posix()
                if not own_source(relative) or not stat.S_ISREG(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                    continue
                with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd), "rb") as handle:
                    info = os.fstat(handle.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4_000_000:
                        raise ValueError(f"Invalid implementation file: {relative}")
                    files[relative] = handle.read(4_000_001)
    if "kernel.py" not in files or sum(map(len, files.values())) > 16_000_000:
        raise ValueError("Expected a self-contained kernel.py and at most 16 MB of implementation source")
    return files


def identity(files):
    hashes = {name: hashlib.sha256(contents).hexdigest() for name, contents in sorted(files.items())}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


class Measurements:
    def __init__(self, run, task, clock, *, evaluate=None, smoke=False):
        self.run = run
        self.task = task
        self.clock = clock
        self.smoke = smoke
        self.evaluate = evaluate
        self.stopping = threading.Event()
        self.serial = threading.Lock()
        self.root = run / "evaluations"
        self.root.mkdir(exist_ok=True)

    def cancelled(self):
        return self.stopping.is_set() or (self.run / "STOP").exists() or (self.clock is not None and self.clock.expired())

    def submit(self, files, *, mode="evaluate", shape=None, workload=None, phase="search", origin=None, repetition=None):
        from evaluator import native_result, run_evaluation, stage_candidate

        with self.serial:
            if phase == "search" and self.cancelled():
                raise RuntimeError("Search has stopped")
            directory = self.root / uuid.uuid4().hex
            directory.mkdir()
            source = directory / "source"
            stage_candidate(files, source)
            digest, hashes = identity(files)
            now = time.time()
            write(directory / "submission.json", dict(id=directory.name, task=self.task, mode=mode, phase=phase, repetition=repetition,
                  source_sha256=digest, files=hashes, submitted_at=now, origin=origin, shape=shape, workload=workload))
            queue = self.clock.queue if self.clock is not None and phase == "search" else None
            cancellation = self.cancelled if phase == "search" else self.stop_requested
            raw = (self.evaluate or run_evaluation)(self.task, source, directory / "result.json",
                mode=mode, phase=phase, shape=shape, workload=workload, queue_state=queue, cancelled=cancellation)
            result = native_result(raw, mode)
            active = self.clock.state()["active_seconds"] if self.clock is not None else None
            result.update(evaluation_id=directory.name, source_sha256=digest, kernel_sha256=hashes["kernel.py"],
                          completed_at=time.time(), active_seconds=active)
            write(directory / "receipt.json", result)
            return result

    def stop_requested(self):
        return self.stopping.is_set() or (self.run / "STOP").exists()

    def receipts(self, *, eligible=False):
        for path in sorted(self.root.glob("*/receipt.json")):
            request = read(path.with_name("submission.json"))
            result = read(path)
            if eligible:
                score = result.get("performance_score")
                if (request["phase"] != "search" or request["mode"] != "evaluate" or not result.get("all_pass")
                        or not isinstance(score, (float, int)) or not math.isfinite(score) or score <= 0
                        or result["active_seconds"] is None or result["active_seconds"] >= self.clock.limit):
                    continue
            yield result

    def latest(self, files):
        digest, _ = identity(files)
        return max((r for r in self.receipts(eligible=True) if r["source_sha256"] == digest),
                   key=lambda r: r["completed_at"], default=None)

    def failed_v0_receipts(self):
        return [r for r in self.receipts() if r.get("mode") == "full" and r.get("all_pass") is False
                and r.get("correctness_total", 0) > 0
                and read(self.root / r["evaluation_id"] / "submission.json")["phase"] == "search"]

    def tool(self, request):
        mode = request.get("mode")
        if self.smoke and mode == "probe":
            result = dict(all_pass=True, smoke_marker=f"ATREX_TOOL_ROUNDTRIP_OK_{uuid.uuid4().hex}", gpu_used=False)
            write(self.run / "tool-probe.json", result)
            return result
        if mode not in {"evaluate", "check", "profile"}:
            raise ValueError("Unsupported Atrex evaluator operation")
        if self.smoke:
            raise ValueError("Model smoke only enables the CPU probe")
        workspace = Path(request["workspace"]).resolve(strict=True)
        if not workspace.is_relative_to(self.run / "campaign") or workspace == self.run / "campaign":
            raise ValueError("Evaluator workspace is outside this run's campaign")
        return self.submit(bundle(workspace), mode=mode, shape=request.get("shape"), origin=str(workspace))


REQUEST_NAME = re.compile(r"([a-f0-9]{32})\.request\.json")


@contextmanager
def tool_server(directory, measurements):
    directory.mkdir(exist_ok=True, mode=0o700)
    for path in directory.glob("*.request.json"):
        path.unlink()

    def serve():
        while not measurements.stopping.wait(0.10):
            for request in sorted(directory.glob("*.request.json")):
                match = REQUEST_NAME.fullmatch(request.name)
                if match is None:
                    continue
                response = directory / f"{match[1]}.response.json"
                try:
                    fd = os.open(request, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    with os.fdopen(fd, "rb") as handle:
                        info = os.fstat(fd)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
                            raise ValueError("Invalid evaluator request file")
                        payload = handle.read(65537)
                    request.unlink()
                    if len(payload) > 65536:
                        raise ValueError("Oversized evaluator request")
                    result = measurements.tool(json.loads(payload))
                except Exception as error:
                    request.unlink(missing_ok=True)
                    result = {"error": f"{type(error).__name__}: {error}"}
                write(response, result)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield
    finally:
        measurements.stopping.set()
        thread.join()
