"""Trusted command evaluator with a shared GPU lock and strict result admission.

This module serializes GPU execution across configured evaluators and profilers.
Trusted evaluators may prepare inputs before receiving permission to use the GPU.
"""
from __future__ import annotations

import csv
import errno
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import threading
import time
import uuid


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _is_link(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _diagnostic_tail(path):
    if not path.is_file() or _is_link(path):
        return None
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - 4000))
        return stream.read(4000).decode("utf-8", errors="replace").strip() or None


def _has_profile_metrics(path):
    if not path.is_file() or _is_link(path) or not 0 < path.stat().st_size <= 32 * 1024 * 1024:
        return False
    columns = None
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.reader(stream):
            if "Metric Name" in row and "Metric Value" in row:
                columns = row.index("Metric Name"), row.index("Metric Value")
            elif columns and max(columns) < len(row) and all(row[i].strip() for i in columns):
                return True
    return False


def _read_evaluator_result(path):
    if _is_link(path) or not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Invalid or oversized evaluator JSON")

    def normalize_failed_output(check):
        if set(check) == {"pass", "max_abs_error", "atol", "rtol"} and check["pass"] is False:
            error = check["max_abs_error"]
            if isinstance(error, float) and not math.isfinite(error):
                check["nonfinite_max_abs_error"] = json.dumps(error)
                check["max_abs_error"] = None
        return check

    # A failed tensor may yield NaN in the historical evaluator. Keep the verdict
    # and diagnostic, while excluding nonfinite timings and leaving raw evidence intact.
    result = json.loads(path.read_text(encoding="utf-8-sig"), object_hook=normalize_failed_output)
    try:
        json.dumps(result, allow_nan=False)
    except ValueError as error:
        raise ValueError("Unexpected nonfinite number in evaluator JSON") from error
    return result


def _write_json(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _GlobalLock:
    """fcntl.flock on Linux; an advisory byte-range lock on Windows."""

    def __init__(self, path):
        self.path = path
        self.stream = None
        self.held = False

    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and _is_link(self.path):
            raise ValueError("Global GPU lock must not be a symlink/reparse point")
        self.stream = self.path.open("a+b")
        # Windows locking can lock a byte beyond EOF. Writing an initializer
        # races with another process locking byte zero of this same file.

    def try_acquire(self):
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.held = True
            return True
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise

    def close(self):
        if self.stream is None:
            return
        try:
            if self.held:
                if os.name == "nt":
                    import msvcrt
                    self.stream.seek(0)
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()
            self.stream = None
            self.held = False


class _ProcessTree:
    """POSIX session or Windows kill-on-close job; no shell commands."""

    def __init__(self, command, cwd, log, *, stderr=subprocess.STDOUT):
        self.job = None
        self.proc = None
        if os.name == "nt":
            self._create_windows_job()
        try:
            self.proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=stderr,
                                         creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
                                         if os.name == "nt" else 0,
                                         start_new_session=os.name != "nt")
            if self.job is not None and not self._kernel.AssignProcessToJobObject(self.job, int(self.proc._handle)):
                # Do not run an untracked evaluation if containment fails.
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW, timeout=10, check=False)
                raise OSError("Could not assign evaluator process to cleanup job")
        except BaseException:
            self.close()
            raise

    def _create_windows_job(self):
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(field, ctypes.c_ulonglong) for field in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._kernel.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self._kernel.TerminateJobObject.restype = wintypes.BOOL
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel.CloseHandle.restype = wintypes.BOOL
        self.job = self._kernel.CreateJobObjectW(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self._kernel.SetInformationJobObject(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self._kernel.CloseHandle(self.job)
            self.job = None
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.job is not None:
            self._kernel.TerminateJobObject(self.job, 1)
            self._kernel.CloseHandle(self.job)
            self.job = None
        elif self.proc is not None and os.name != "nt":
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        if self.proc is not None:
            self.proc.wait(timeout=10)


def normalize_result(raw, shape_ids):
    """Return status/latencies/error for the fixed evaluator JSON schema."""
    if not isinstance(raw, dict):
        return "error", {}, "Evaluator output is not a JSON object"
    if raw.get("mode") != "evaluate":
        return "error", {}, "Expected mode=evaluate; profiling/self-check is not a score"
    if raw.get("returncode", 0) != 0:
        return "error", {}, "Evaluator result reports a nonzero returncode"
    if raw.get("all_pass") is not True:
        return "incorrect", {}, "Full-workload correctness did not pass"
    rows = raw.get("shapes")
    if not isinstance(rows, dict) or set(rows) != set(shape_ids):
        return "error", {}, "Evaluator must return exactly the frozen shape set"
    values = {}
    for shape in shape_ids:
        row = rows[shape]
        if not isinstance(row, dict) or row.get("all_pass") is not True:
            return "incorrect", {}, "Per-shape correctness did not pass"
        try:
            values[shape] = _positive(row["candidate"]["median_us"], "candidate median_us")
        except (KeyError, TypeError, ValueError):
            return "error", {}, "Missing, nonpositive or nonfinite candidate timing"
    return "ok", values, None


def _diagnostic_verdict(raw, shape_id, mode, workload=None):
    rows = raw.get("shapes") if isinstance(raw, dict) else None
    if (not isinstance(rows, dict) or set(rows) != {shape_id} or raw.get("mode") != mode or
            type(raw.get("all_pass")) is not bool or not isinstance(rows[shape_id], dict) or
            rows[shape_id].get("all_pass") is not raw["all_pass"] or raw.get("returncode", 0) != 0):
        return None
    if workload is not None:
        cases = rows[shape_id].get("workloads")
        if (not isinstance(cases, dict) or set(cases) != {workload} or not isinstance(cases[workload], dict)
                or cases[workload].get("all_pass") is not raw["all_pass"]):
            return None
    return raw["all_pass"]


class CommandEvaluator:
    def __init__(self, config: dict, shape_ids: list[str]):
        self.config = dict(config)
        self.shape_ids = list(shape_ids)
        if not self.shape_ids or any(not isinstance(s, str) or not s or "," in s for s in self.shape_ids):
            raise ValueError("Nonempty comma-free shape IDs required")
        if len(set(self.shape_ids)) != len(self.shape_ids):
            raise ValueError("Duplicate shape IDs")
        self.command = self.config.get("command")
        if not isinstance(self.command, list) or not self.command or any(not isinstance(s, str) or not s for s in self.command):
            raise ValueError("command must be a nonempty argument list")
        self.prepare_before_gpu_lock = self.config.get("prepare_before_gpu_lock", False)
        self.quick_check = self.config.get("quick_check", False)
        if type(self.prepare_before_gpu_lock) is not bool or type(self.quick_check) is not bool:
            raise ValueError("prepare_before_gpu_lock and quick_check must be booleans")
        self.profile_config = self.config.get("profile")
        if self.profile_config is not None or self.quick_check:
            if self.command.count("--mode") != 1 or not {"{shapes}", "{output}"} <= set(self.command):
                raise ValueError("Diagnostics require --mode evaluate and the shapes and output command placeholders")
            self.mode_index = self.command.index("--mode") + 1
            if self.command[self.mode_index:self.mode_index + 1] != ["evaluate"]:
                raise ValueError("Diagnostics require --mode evaluate in the evaluator command")
        if self.quick_check and "{seeds}" not in self.command:
            raise ValueError("Quick check requires the seeds command placeholder")
        if self.profile_config is not None:
            if not isinstance(self.profile_config, dict) or set(self.profile_config) - {"ncu", "launch_cap", "capture"}:
                raise ValueError("profile must contain ncu and may set launch_cap and capture")
            executable = self.profile_config.get("ncu")
            if not isinstance(executable, str) or not Path(executable).is_absolute():
                raise ValueError("profile.ncu must be an absolute executable path")
            launch_cap = self.profile_config.get("launch_cap", 8)
            if type(launch_cap) is not int or launch_cap <= 0:
                raise ValueError("profile.launch_cap must be a positive integer")
            capture = self.profile_config.get("capture", "wrapper")
            if capture not in ("wrapper", "evaluator"):
                raise ValueError("Unknown NCU capture location")
            if self.prepare_before_gpu_lock and capture != "evaluator":
                raise ValueError("Phased preparation requires evaluator-managed NCU capture")
            self.profile_config = {"ncu": executable, "launch_cap": launch_cap, "capture": capture}
        lock = self.config.get("global_gpu_lock")
        if not isinstance(lock, str) or not lock or not Path(lock).is_absolute():
            raise ValueError("An explicit absolute global_gpu_lock is required")
        self.lock_path = Path(lock)
        if self.config.get("budget_mode") == "time_only":
            if any(self.config.get(key) is not None for key in ("timeout_seconds", "queue_timeout_seconds")):
                raise ValueError("time_only delegates the search deadline to the controller")
            self.timeout = self.queue_timeout = None
        else:
            self.timeout = _positive(self.config.get("timeout_seconds", 600), "timeout_seconds")
            self.queue_timeout = _positive(self.config.get("queue_timeout_seconds", 86400), "queue_timeout_seconds")
        self.seeds = {}
        for phase, default in (("search", [0, 1]), ("final", [101, 102, 103])):
            seeds = self.config.get(phase + "_seeds", default)
            if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
                raise ValueError("Seeds must be a nonempty list of distinct nonnegative integers")
            self.seeds[phase] = list(seeds)
        self._state_lock = threading.Lock()
        self._execution_lock = threading.Lock()
        self._cancel = threading.Event()
        self._queued_at = None
        self._queue_total = 0.0
        self.queue_active_callback = None

    def queue_seconds(self):
        """Cumulative GPU-lock waiting, including an active wait, on this instance."""
        with self._state_lock:
            return self._queue_total + (time.monotonic() - self._queued_at if self._queued_at is not None else 0)

    def cancel(self):
        """Stop queued/running evaluation; explicit idle-only reset permits reuse."""
        self._cancel.set()

    def reset_cancelled(self):
        """Clear cancellation only while no evaluation owns this instance."""
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError("Cannot reset cancellation while evaluation is running")
        try:
            self._cancel.clear()
        finally:
            self._execution_lock.release()

    def evaluate(self, source_dir: Path, record_dir: Path, *, phase="search") -> dict:
        if phase not in self.seeds:
            raise ValueError("phase must be search or final")
        return self._run(source_dir, record_dir, phase, self.shape_ids)

    def profile(self, source_dir: Path, record_dir: Path, shape_id: str) -> dict:
        """Check and profile one assigned shape without producing a score."""
        if self.profile_config is None:
            raise ValueError("Profiling is disabled")
        if shape_id not in self.shape_ids:
            raise ValueError("Profile shape is outside the assigned workload")
        return self._run(source_dir, record_dir, "search", [shape_id], mode="profile")

    def check(self, source_dir: Path, record_dir: Path, shape_id: str, workload=None) -> dict:
        """Run one search seed on one assigned shape or a workload within it."""
        if not self.quick_check:
            raise ValueError("Quick check is disabled")
        if shape_id not in self.shape_ids:
            raise ValueError("Check shape is outside the assigned workload")
        if workload is not None:
            try:
                parsed = uuid.UUID(workload) if isinstance(workload, str) else None
            except ValueError:
                parsed = None
            if parsed is None or workload not in (str(parsed), parsed.hex):
                raise ValueError("Check workload must be a canonical UUID")
        return self._run(source_dir, record_dir, "search", [shape_id], mode="check", workload=workload)

    def _wait_process(self, tree, deadline, result):
        while tree.proc.poll() is None:
            if self._cancel.is_set():
                result["error"] = "Evaluation cancelled during execution"
                break
            if deadline is not None and time.monotonic() >= deadline:
                result.update(status="timeout", error="Evaluator execution timeout")
                break
            self._cancel.wait(0.025)
        return tree.proc.poll()

    def _run_process(self, command, cwd, stdout, deadline, result, *, stderr=subprocess.STDOUT):
        tree = _ProcessTree(command, cwd, stdout, stderr=stderr)
        try:
            return self._wait_process(tree, deadline, result)
        finally:
            tree.close()

    def _acquire_gpu(self, lock, result, tree=None):
        lock.open()
        queued_at = time.monotonic()
        with self._state_lock:
            self._queued_at = queued_at
        if self.queue_active_callback is not None:
            self.queue_active_callback(False)
        try:
            while True:
                if self._cancel.is_set():
                    result["error"] = "Evaluation cancelled before execution"
                    return None
                if tree is not None and tree.proc.poll() is not None:
                    result["error"] = "Evaluator exited before GPU permission was granted"
                    return None
                if lock.try_acquire():
                    return time.monotonic()
                if self.queue_timeout is not None and time.monotonic() - queued_at >= self.queue_timeout:
                    result.update(status="timeout", error="GPU lock queue timeout")
                    return None
                self._cancel.wait(0.05)
        finally:
            result["queue_seconds"] = time.monotonic() - queued_at
            with self._state_lock:
                self._queue_total += result["queue_seconds"]
                self._queued_at = None
            if self.queue_active_callback is not None:
                self.queue_active_callback(True)

    def _await_cpu_preparation(self, tree, ready, deadline, result):
        while True:
            if self._cancel.is_set():
                result["error"] = "Evaluation cancelled during CPU preparation"
                return False
            if tree.proc.poll() is not None:
                result["error"] = "Evaluator exited during CPU preparation"
                return False
            if deadline is not None and time.monotonic() >= deadline:
                result.update(status="timeout", error="Evaluator CPU preparation timeout")
                return False
            if ready.exists() or ready.is_symlink():
                if _is_link(ready) or not ready.is_file():
                    raise ValueError("Invalid evaluator readiness marker")
                return True
            self._cancel.wait(0.025)

    def _run_prepared(self, command, cwd, log, lock, ready, permit, result):
        """CPU preparation is charged to search, while GPU-lock waiting is separate."""
        began = time.monotonic()
        deadline = began + self.timeout if self.timeout is not None else None
        acquired_at = None
        tree = _ProcessTree(command, cwd, log)
        try:
            prepared = self._await_cpu_preparation(tree, ready, deadline, result)
            result["preparation_seconds"] = time.monotonic() - began
            if not prepared:
                return tree.proc.poll(), deadline
            acquired_at = self._acquire_gpu(lock, result, tree)
            if acquired_at is None:
                return tree.proc.poll(), deadline
            if deadline is not None:
                deadline += result["queue_seconds"]
            if self._cancel.is_set():
                result["error"] = "Evaluation cancelled before execution"
                return tree.proc.poll(), deadline
            if deadline is not None and time.monotonic() >= deadline:
                result.update(status="timeout", error="Evaluator execution timeout")
                return tree.proc.poll(), deadline
            permit.touch(exist_ok=False)
            return self._wait_process(tree, deadline, result), deadline
        finally:
            try:
                tree.close()
            finally:
                if acquired_at is not None:
                    result["gpu_seconds"] = time.monotonic() - acquired_at
                lock.close()

    def _finish_profile(self, result, shape_id, record_dir, import_command, cwd, deadline):
        verdict = _diagnostic_verdict(result["raw_result"], shape_id, "profile")
        if verdict is not None:
            result["all_pass"] = verdict
        if result["error"] is not None:
            return
        if verdict is False:
            result.update(status="incorrect", profile_status="not_collected_incorrect",
                          error="Requested shape correctness did not pass")
            return
        if result["returncode"] != 0:
            result["error"] = f"NCU exited with code {result['returncode']}"
            return
        if verdict is None:
            result["error"] = "Expected profile correctness for exactly the requested shape"
            result["diagnostic"] = _diagnostic_tail(record_dir / "evaluation.log")
            return
        report = record_dir / "profile.ncu-rep"
        if not report.is_file() or _is_link(report) or report.stat().st_size == 0:
            result["error"] = "NCU did not produce a profile report"
            return
        csv_path = record_dir / "profile.csv"
        import_log = record_dir / "profile-import.log"
        with csv_path.open("xb") as output, import_log.open("xb") as log:
            code = self._run_process(import_command, cwd, output, deadline, result, stderr=log)
        result["profile_import_returncode"] = code
        if result["error"] is not None:
            return
        if code != 0:
            result["error"] = f"NCU report import exited with code {code}"
            result["diagnostic"] = _diagnostic_tail(import_log)
            return
        if not _has_profile_metrics(csv_path):
            result["error"] = "NCU did not export metric rows"
            return
        result.update(status="ok", profile_status="collected")

    def _run(self, source_dir: Path, record_dir: Path, phase, shape_ids, *, mode="evaluate", workload=None):
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError("One evaluation at a time per evaluator instance")
        lock = _GlobalLock(self.lock_path)
        acquired_at = None
        owns_record = False
        profile = mode == "profile"
        phased = self.prepare_before_gpu_lock
        result = {"status": "error", "all_pass": False, "latencies_us": {}, "raw_result": {},
                  "queue_seconds": 0.0, "gpu_seconds": 0.0, "error": None}
        if profile:
            result.update(profile_status="collection_failed", profile_artifacts={})
        record_dir = Path(record_dir).absolute()
        try:
            source_dir = Path(source_dir).absolute()
            if _is_link(source_dir) or _is_link(source_dir / "candidate.py"):
                raise ValueError("Candidate source must not be a symlink/reparse point")
            source_dir = source_dir.resolve(strict=True)
            record_dir.mkdir(parents=True, exist_ok=True)
            if _is_link(record_dir):
                raise ValueError("Evaluation record directory must not be a link")
            output = record_dir / "evaluation.json"
            log_path = record_dir / "evaluation.log"
            ready = record_dir / "gpu-ready"
            permit = record_dir / "gpu-permit"
            artifacts = {"log": log_path, "report": record_dir / "profile.ncu-rep",
                         "csv": record_dir / "profile.csv", "import_log": record_dir / "profile-import.log"} if profile else {}
            evidence = [output, log_path, record_dir / "invocation.json", record_dir / "normalized.json", *artifacts.values()]
            if phased:
                evidence.extend((ready, permit))
            if any(path.exists() or path.is_symlink() for path in evidence):
                raise FileExistsError("Evaluation evidence already exists; use a new record directory")
            owns_record = True
            seeds = self.seeds[phase][:1] if mode == "check" else self.seeds[phase]
            substitutions = {"candidate": str(source_dir / "candidate.py"), "source_dir": str(source_dir),
                             "output": str(output), "shapes": ",".join(shape_ids), "phase": phase,
                             "seeds": ",".join(str(s) for s in seeds)}
            command = []
            for argument in self.command:
                for name, value in substitutions.items():
                    argument = argument.replace("{" + name + "}", value)
                if re.search(r"\{[a-z_]+\}", argument):
                    raise ValueError("Unknown evaluator command placeholder")
                command.append(argument)
            invocation = {"command": command, "phase": phase, "shape_ids": shape_ids, "seeds": seeds,
                          "global_gpu_lock": str(self.lock_path), "timeout_seconds": self.timeout}
            if mode != "evaluate":
                command[self.mode_index] = mode
                invocation["mode"] = mode
            if workload is not None:
                command.extend(["--workload", workload])
                invocation["workload"] = workload
            if profile:
                ncu = self.profile_config["ncu"]
                launch_cap = str(self.profile_config["launch_cap"])
                if self.profile_config["capture"] == "evaluator":
                    command.extend(["--ncu", ncu, "--ncu-launch-cap", launch_cap,
                                    "--ncu-report", str(artifacts["report"])])
                else:
                    command = [ncu, "--profile-from-start", "off", "--target-processes", "all", "--set", "basic",
                               "--launch-count", launch_cap, "--export", str(record_dir / "profile"), *command]
                import_command = [ncu, "--import", str(artifacts["report"]), "--csv", "--page", "details"]
                invocation.update(command=command, import_command=import_command)
            if phased:
                command.extend(["--gpu-ready", str(ready), "--gpu-permit", str(permit)])
            _write_json(record_dir / "invocation.json", invocation)
            cwd = self.config.get("cwd") or str(source_dir)
            if phased:
                with log_path.open("xb") as log:
                    finished_code, deadline = self._run_prepared(command, cwd, log, lock, ready, permit, result)
            else:
                acquired_at = self._acquire_gpu(lock, result)
                if acquired_at is None:
                    return result
                deadline = time.monotonic() + self.timeout if self.timeout is not None else None
                with log_path.open("xb") as log:
                    finished_code = self._run_process(command, cwd, log, deadline, result)
            result["returncode"] = finished_code
            if finished_code not in (0, None):
                result["diagnostic"] = _diagnostic_tail(log_path)
            if output.exists():
                result["raw_result"] = _read_evaluator_result(output)
            if profile:
                self._finish_profile(result, shape_ids[0], record_dir, import_command, cwd, deadline)
                return result
            if result["error"] is not None:
                return result
            if finished_code != 0:
                result["error"] = f"Evaluator exited with code {finished_code}"
                return result
            if not output.exists():
                result["error"] = "Evaluator produced no output JSON"
                result["diagnostic"] = _diagnostic_tail(log_path)
                return result
            if mode == "check":
                verdict = _diagnostic_verdict(result["raw_result"], shape_ids[0], mode, workload)
                if verdict is None:
                    result["error"] = "Expected quick-check correctness for exactly the requested selection"
                elif verdict:
                    result.update(status="ok", all_pass=True)
                else:
                    result.update(status="incorrect", error="Quick-check correctness did not pass")
                return result
            status, values, error = normalize_result(result["raw_result"], shape_ids)
            result.update(status=status, all_pass=status == "ok", latencies_us=values, error=error)
            return result
        except FileExistsError:
            raise  # Evidence collisions must never overwrite a prior result.
        except Exception as error:
            result.update(status="error", latencies_us={}, error=str(error))
            return result
        finally:
            if acquired_at is not None:
                result["gpu_seconds"] = time.monotonic() - acquired_at
            try:
                lock.close()
            finally:
                self._execution_lock.release()
            if owns_record and record_dir.is_dir() and not (record_dir / "normalized.json").exists():
                if profile:
                    result["profile_artifacts"] = {key: path.name for key, path in artifacts.items()
                                                   if path.is_file() and not _is_link(path)}
                _write_json(record_dir / "normalized.json", result)
