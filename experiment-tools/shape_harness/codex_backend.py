"""Codex app-server adapter for one isolated parent-optimization attempt.

Only generate() starts Codex. Importing this module never reads credentials,
starts a model, or touches a GPU. Protocol limits are monitored, not server-side
token reservations: an in-flight model request can overshoot a token cap.
"""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time


_SECRET_KEYS = {"authorization", "apikey", "api_key", "access_token", "accesstoken",
                "refresh_token", "refreshtoken", "id_token", "idtoken"}
_GOAL_STATUSES = {"active", "paused", "blocked", "usageLimited", "budgetLimited", "complete"}
_RESTRICTED_PROFILE = "shape-harness"


def _redact(value):
    if isinstance(value, dict):
        return {k: "[REDACTED]" if k.lower() in _SECRET_KEYS else _redact(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _usage(total):
    names = {"inputTokens": "input_tokens", "cachedInputTokens": "cached_input_tokens",
             "outputTokens": "output_tokens"}
    if not isinstance(total, dict):
        raise ValueError("Missing tokenUsage.total")
    out = {}
    for raw, normal in names.items():
        number = total.get(raw)
        if type(number) is not int or number < 0:
            raise ValueError(f"Invalid or missing token usage field: {raw}")
        out[normal] = number
    if out["cached_input_tokens"] > out["input_tokens"]:
        raise ValueError("Cached input exceeds total input")
    return out


def _budget_tokens(usage):
    return usage["input_tokens"] - usage["cached_input_tokens"] + usage["output_tokens"]


class _WindowsJob:
    """Kill-on-close container for this app-server and its child tool processes."""
    def __init__(self):
        import ctypes
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.kernel.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self.kernel.TerminateJobObject.restype = wintypes.BOOL
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, proc):
        if not self.kernel.AssignProcessToJobObject(self.handle, int(proc._handle)):
            raise OSError("Cannot contain the Codex process in a cleanup Job Object")

    def close(self):
        if self.handle:
            self.kernel.TerminateJobObject(self.handle, 1)
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _stop_tree(proc):
    """Terminate this adapter's own process group/tree, never unrelated Codex."""
    if os.name == "nt":
        if proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=10,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        proc.wait(timeout=3)
    # A parent may exit before a child; POSIX groups can outlive their leader.
    if os.name != "nt":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class _AppServer:
    def __init__(self, command, workspace, trace_dir):
        self.events = queue.Queue()
        self.backlog = deque()
        self.counter = 0
        self.log_lock = threading.Lock()
        self.log = (trace_dir / "protocol.jsonl").open("x", encoding="utf-8")
        self.stderr = (trace_dir / "app-server.stderr.log").open("x", encoding="utf-8")
        self.job = None
        self.proc = None
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        try:
            if os.name == "nt":
                self.job = _WindowsJob()
            self.proc = subprocess.Popen(command, cwd=workspace, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=self.stderr,
                                         text=True, encoding="utf-8", errors="strict", bufsize=1,
                                         **kwargs)
            if self.job is not None:
                self.job.assign(self.proc)
        except BaseException:
            if self.proc is not None:
                _stop_tree(self.proc)
            if self.job is not None:
                self.job.close()
            self.log.close(); self.stderr.close()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _log(self, direction, message):
        with self.log_lock:
            self.log.write(json.dumps({"direction": direction, "time": time.time(),
                                       "message": _redact(message)}, ensure_ascii=False) + "\n")
            self.log.flush()

    def _read(self):
        try:
            for line in self.proc.stdout:
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise ValueError("Protocol message is not an object")
                except (ValueError, TypeError) as exc:
                    self.events.put({"_transport_error": f"Malformed app-server JSON: {exc}"})
                    return
                self._log("server", message)
                self.events.put(message)
        except (OSError, UnicodeError) as exc:
            self.events.put({"_transport_error": str(exc)})
        finally:
            self.events.put({"_transport_eof": True})

    def send(self, message):
        self._log("client", message)
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def raw(self, timeout):
        message = self.events.get(timeout=max(0.001, timeout))
        if "_transport_error" in message:
            raise RuntimeError(message["_transport_error"])
        if "_transport_eof" in message:
            raise RuntimeError("Codex app-server closed its protocol stream")
        if "id" in message and "method" in message:
            self.send({"id": message["id"], "error": {"code": -32601,
                       "message": "Interactive requests are unavailable in this fixed harness."}})
            raise RuntimeError(f"Unexpected server request: {message['method']}")
        return message

    def call(self, method, params, timeout):
        self.counter += 1
        ident = self.counter
        self.send({"id": ident, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                message = self.raw(min(0.1, deadline - time.monotonic()))
            except queue.Empty:
                continue
            if message.get("id") == ident and "method" not in message:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                if "result" not in message:
                    raise RuntimeError(f"{method}: response lacks result")
                return message["result"]
            self.backlog.append(message)
        raise TimeoutError(f"Codex RPC timed out: {method}")

    def event(self, timeout=0.1):
        return self.backlog.popleft() if self.backlog else self.raw(timeout)

    def close(self):
        try:
            if self.job is not None:
                self.job.close()
                self.proc.wait(timeout=5)
            else:
                _stop_tree(self.proc)
            self.reader.join(timeout=5)
        finally:
            for stream in (self.proc.stdin, self.proc.stdout, self.stderr, self.log):
                try:
                    stream.close()
                except OSError:
                    pass


class _NativeGoal:
    """Track the server-owned Goal and its automatically started turns."""

    def __init__(self, thread_id, objective):
        self.thread_id = thread_id
        self.objective = objective
        self.state = None
        self.turns = {}
        self.turn_error = None

    @property
    def active_turns(self):
        return [ident for ident, status in self.turns.items() if status == "inProgress"]

    def update(self, goal):
        if (not isinstance(goal, dict) or goal.get("threadId") != self.thread_id
                or goal.get("objective") != self.objective or goal.get("status") not in _GOAL_STATUSES):
            raise RuntimeError("Unexpected native Goal identity or state")
        if goal.get("tokenBudget") is not None:
            raise RuntimeError("Native Goal unexpectedly has a server-side token budget")
        self.state = goal["status"]

    def observe(self, method, params):
        if method == "thread/goal/updated":
            self.update(params.get("goal"))
        elif method == "thread/goal/cleared":
            self.state = "cleared"
        elif method in {"turn/started", "turn/completed"}:
            turn = params.get("turn", {})
            ident = turn.get("id")
            status = turn.get("status")
            if not isinstance(ident, str) or not ident:
                raise RuntimeError("Missing native Goal turn ID")
            if method == "turn/started":
                if ident in self.turns or status != "inProgress":
                    raise RuntimeError("Unexpected native Goal turn/start notification")
            elif status not in {"completed", "interrupted", "failed"}:
                raise RuntimeError("Unexpected native Goal turn/completed notification")
            elif status != "completed":
                self.turn_error = f"Native Goal turn ended with {status}: {turn.get('error')}"
            self.turns[ident] = status

    def usage_complete(self, usage_turn_id):
        return bool(self.turns) and not self.active_turns and usage_turn_id == next(reversed(self.turns))


class CodexBackend:
    """One fresh Codex thread per generate call; source lineage is owned outside.

    command is the entire app-server invocation (for example a wrapper that mounts
    an isolated Linux filesystem), or None for the installed codex executable.
    Credentials and CODEX_HOME are inherited unchanged and never copied here.
    """
    def __init__(self, command: list[str] | None = None):
        if command is not None and (not isinstance(command, list) or not command or
                                    any(not isinstance(v, str) or not v for v in command)):
            raise ValueError("command must be a nonempty argv list")
        self.command = command or ["codex", "app-server", "--listen", "stdio://"]

    def generate(self, request: dict) -> dict:
        workspace = Path(request["workspace"]).resolve(strict=True)
        if not workspace.is_dir():
            raise ValueError("workspace must be an existing directory")
        trace_dir = Path(request["trace_dir"]).resolve()
        roots = [workspace] + [Path(v).resolve(strict=True) for v in request.get("additional_writable_roots", [])]
        if any(trace_dir.is_relative_to(root) for root in roots):
            raise ValueError("trace_dir must be outside Agent writable roots")
        for key in ("prompt", "model", "effort"):
            if not isinstance(request.get(key), str) or not request[key].strip():
                raise ValueError(f"A nonempty {key} is required")
        max_seconds = _positive(request["max_seconds"], "max_seconds")
        time_only = request.get("budget_mode") == "time_only"
        allow_subagents = request.get("allow_subagents", False)
        if type(allow_subagents) is not bool:
            raise ValueError("allow_subagents must be a boolean")
        if allow_subagents and not time_only:
            raise ValueError("allow_subagents requires time_only because token limits track the primary thread")
        continue_same_thread = request.get("continue_same_thread", False)
        if type(continue_same_thread) is not bool or (continue_same_thread and not time_only):
            raise ValueError("continue_same_thread is a boolean option for time_only searches")
        native_goal = request.get("native_goal")
        reactivate_goal = request.get("reactivate_goal_until_budget", False)
        if type(reactivate_goal) is not bool or (reactivate_goal and native_goal is None):
            raise ValueError("reactivate_goal_until_budget requires a native Goal and a boolean")
        first_user_message = request.get("first_user_message")
        on_first_user_message = request.get("on_first_user_message")
        if first_user_message is not None:
            if (not native_goal or not isinstance(first_user_message, str) or not first_user_message.strip()
                    or not callable(on_first_user_message)):
                raise ValueError("A checkpoint message requires a native Goal and a dispatch clock")
        if native_goal is not None:
            if not isinstance(native_goal, str) or not native_goal.strip() or not time_only or continue_same_thread:
                raise ValueError("native_goal requires a nonempty objective and time_only without manual continuation")
            native_goal = "\n\n".join((request["prompt"].strip(), native_goal.strip()))
            if len(native_goal) > 4000:
                raise ValueError("Native Goal objective exceeds the Codex 4000-character limit")
        max_tokens = request.get("max_tokens")
        if time_only:
            if max_tokens is not None or request.get("max_wall_seconds") is not None:
                raise ValueError("time_only accepts only an active-time limit")
            max_wall = None
        else:
            max_wall = _positive(request.get("max_wall_seconds", max_seconds * 10 + 60), "max_wall_seconds")
            if type(max_tokens) is not int or max_tokens <= 0:
                raise ValueError("max_tokens must be a positive integer")
        queue_seconds = request.get("queue_seconds", lambda: 0.0)
        if not callable(queue_seconds):
            raise ValueError("queue_seconds must be a callable")
        should_cancel = request.get("should_cancel", lambda: False)
        if not callable(should_cancel):
            raise ValueError("should_cancel must be a callable")
        interrupt_grace = _positive(request.get("interrupt_grace_seconds", 10), "interrupt_grace_seconds")
        rpc_timeout = _positive(request.get("rpc_timeout_seconds", 30), "rpc_timeout_seconds")
        trace_dir.mkdir(parents=True, exist_ok=True)
        # Existing protocol/result means an attempt already started. Never overwrite
        # it and silently spend another attempt on the same evidence directory.
        if any((trace_dir / name).exists() for name in ("protocol.jsonl", "backend-result.json")):
            raise FileExistsError("Existing Codex attempt must be explicitly recovered")
        began = time.monotonic()
        app = None
        thread_id = turn_id = None
        turn_ids = []
        goal = None
        usage_turn_id = None
        submitted_turn = False
        expired_before_turn = False
        usage = None
        usage_valid = True
        completed_event = False
        status, error, stop_reason = "error", None, None
        last_queue = 0.0
        interrupted_at = None
        config = {"model_reasoning_effort": request["effort"], "project_doc_max_bytes": 0,
                  "web_search": "disabled",
                  "features.multi_agent": allow_subagents, "features.goals": native_goal is not None,
                  "features.memories": False, "memories.use_memories": False,
                  "features.apps": False, "features.plugins": False, "features.hooks": False,
                  "skills.include_instructions": False}
        restricted = request.get("restrict_read_access", False)
        if restricted:
            filesystem = {":root": "deny", ":minimal": "read", ":slash_tmp": "write", ":tmpdir": "write"}
            filesystem.update({str(Path(path).resolve(strict=True)): "read" for path in request.get("readable_roots", [])})
            filesystem.update({str(path): "write" for path in roots})
            config["default_permissions"] = _RESTRICTED_PROFILE
            config["permissions"] = {_RESTRICTED_PROFILE: {"filesystem": filesystem, "network": {"enabled": False}}}
            config["shell_environment_policy"] = {"inherit": "core",
                                                   "include_only": ["PATH", "HOME", "LANG", "LC_*", "TMPDIR"]}
            sandbox = {"type": "permissionProfile", "id": _RESTRICTED_PROFILE,
                       "filesystem": filesystem, "networkAccess": False}
            thread_policy = turn_policy = {"permissions": _RESTRICTED_PROFILE}
        else:
            config["sandbox_workspace_write.network_access"] = False
            sandbox = {"type": "workspaceWrite", "writableRoots": [str(p) for p in roots], "networkAccess": False}
            if native_goal is not None:
                sandbox.update(excludeTmpdirEnvVar=False, excludeSlashTmp=False)
            thread_policy = {"sandbox": "workspace-write"}
            turn_policy = {"sandboxPolicy": sandbox}

        def clocks():
            nonlocal last_queue
            elapsed = time.monotonic() - began
            waiting = queue_seconds()
            if isinstance(waiting, bool) or not isinstance(waiting, (int, float)) or not math.isfinite(waiting) or waiting < 0 or waiting + 0.01 < last_queue:
                raise ValueError("Invalid/non-monotonic trusted GPU queue accounting")
            last_queue = float(waiting)
            if first_user_message is not None and not submitted_turn:
                return elapsed, 0.0
            return elapsed, max(0.0, elapsed - min(elapsed, last_queue))

        def limit_reason():
            if should_cancel():
                return "operator_interrupt"
            wall, active = clocks()
            if max_tokens is not None and usage is not None and _budget_tokens(usage) >= max_tokens:
                return "token_limit"
            if max_wall is not None and wall >= max_wall:
                return "wall_time_limit"
            if active >= max_seconds:
                return "active_time_limit"
            return None

        def timeout():
            if should_cancel():
                raise TimeoutError("Codex cancellation requested")
            if first_user_message is not None and not submitted_turn:
                return rpc_timeout
            wall, active = clocks()
            remaining = min(max_seconds - active, rpc_timeout)
            if max_wall is not None:
                remaining = min(remaining, max_wall - wall)
            if remaining <= 0:
                raise TimeoutError("Budget elapsed during Codex setup")
            return remaining

        def consume(message):
            nonlocal usage, usage_turn_id, usage_valid, completed_event, status, error
            params = message.get("params", {})
            if params.get("threadId") != thread_id:
                return
            method = message.get("method")
            if goal is not None:
                goal.observe(method, params)
            if method == "thread/tokenUsage/updated" and (goal is not None or turn_id is None
                                                          or params.get("turnId") == turn_id):
                try:
                    latest = _usage(params.get("tokenUsage", {}).get("total"))
                    if usage is not None and any(latest[k] < usage[k] for k in usage):
                        raise ValueError("Cumulative token usage regressed")
                    usage = latest
                    usage_turn_id = params.get("turnId")
                except (ValueError, TypeError):
                    usage_valid = False
                    raise
            elif method == "model/rerouted" and params.get("toModel") != request["model"]:
                raise RuntimeError("Requested model was rerouted; no fallback is accepted")
            elif goal is None and method == "turn/completed" and params.get("turn", {}).get("id") == turn_id:
                completed_event = True
                turn_status = params["turn"].get("status")
                if stop_reason is not None:
                    status = "budget_exhausted"
                elif turn_status == "completed":
                    status = "completed"
                else:
                    status = "error"
                    error = f"Codex turn ended with {turn_status}: {params['turn'].get('error')}"

        def follow_native_goal():
            nonlocal submitted_turn, stop_reason, began, last_queue
            # Native Goal turns can start at once, without a turn/start override.
            app.call("thread/settings/update", {"threadId": thread_id, "approvalPolicy": "never",
                     **turn_policy}, timeout())
            if first_user_message is not None:
                while True:
                    try:
                        consume(app.event(0.001))
                    except queue.Empty:
                        break
                if goal.turns or goal.state is not None:
                    raise RuntimeError("The checkpoint thread advanced before the assigned message")
                began = time.monotonic()
                on_first_user_message(began)
                last_queue = 0.0
                submitted_turn = True
                opened = app.call("turn/start", {"threadId": thread_id, "cwd": str(workspace),
                                  "model": request["model"], "effort": request["effort"],
                                  "approvalPolicy": "never", **turn_policy,
                                  "input": [{"type": "text", "text": first_user_message}]}, rpc_timeout)
                first_id = opened["turn"]["id"]
                interrupt_deadline = None
                while True:
                    try:
                        consume(app.event(0.05))
                    except queue.Empty:
                        pass
                    if set(goal.turns) - {first_id} or goal.state is not None:
                        raise RuntimeError("Unexpected Goal or model turn during checkpoint continuation")
                    reason = limit_reason()
                    if goal.turns.get(first_id) in {"completed", "interrupted", "failed"}:
                        if goal.turn_error and interrupt_deadline is None:
                            raise RuntimeError(goal.turn_error)
                        if reason is not None or interrupt_deadline is not None:
                            stop_reason = stop_reason or reason
                            return "budget_exhausted"
                        break
                    if reason is not None and interrupt_deadline is None:
                        stop_reason = reason
                        app.call("turn/interrupt", {"threadId": thread_id, "turnId": first_id},
                                 min(2.0, interrupt_grace))
                        interrupt_deadline = time.monotonic() + interrupt_grace
                    if interrupt_deadline is not None and time.monotonic() >= interrupt_deadline:
                        raise TimeoutError("The checkpoint turn did not acknowledge interruption")

            prior_turns = len(goal.turns)
            def activate():
                nonlocal submitted_turn
                activation_timeout = timeout()
                submitted_turn = True  # The RPC can start a model even if its reply is lost.
                activated = app.call("thread/goal/set", {"threadId": thread_id, "objective": native_goal,
                                     "status": "active", "tokenBudget": None, "origin": "user"}, activation_timeout)
                goal.update(activated.get("goal"))
                if goal.state != "active":
                    raise RuntimeError(f"Native Goal did not activate: {goal.state}")

            def record(event):
                wall, active = clocks()
                with (trace_dir / "goal-lifecycle.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"event": event, "thread_id": thread_id,
                                             "turn_count": len(goal.turns), "active_seconds": active,
                                             "wall_seconds": wall, "unix_time": time.time()}) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())

            activate()
            first_turn_deadline = time.monotonic() + rpc_timeout
            interrupted_turns = set()
            shutdown_deadline = None
            while True:
                quiet = False
                try:
                    consume(app.event(0.05))
                except queue.Empty:
                    quiet = True

                if shutdown_deadline is not None:
                    # Drain the notifications delivered ahead of the durable pause reply
                    # before choosing a turn ID, including any last native continuation.
                    if not app.backlog:
                        for ident in goal.active_turns:
                            if ident not in interrupted_turns:
                                app.call("turn/interrupt", {"threadId": thread_id, "turnId": ident},
                                         min(2.0, interrupt_grace))
                                interrupted_turns.add(ident)
                    if quiet and goal.turns and not goal.active_turns:
                        return "budget_exhausted"
                    if time.monotonic() >= shutdown_deadline:
                        raise TimeoutError("Native Goal did not settle its turns at the external deadline")
                else:
                    if goal.turn_error is not None:
                        raise RuntimeError(goal.turn_error)
                    if goal.state != "active" and not goal.active_turns:
                        if goal.state != "complete" or len(goal.turns) <= prior_turns:
                            raise RuntimeError(f"Native Goal ended without completion: {goal.state}")
                        if not reactivate_goal:
                            stop_reason = "goal_complete"
                            return "completed"
                        if not app.backlog:
                            reason = limit_reason()
                            if reason is not None:
                                stop_reason = reason
                                return "budget_exhausted"
                            record("early_completion")
                            prior_turns = len(goal.turns)
                            activate()
                            record("reactivated")
                            first_turn_deadline = time.monotonic() + rpc_timeout

                reason = limit_reason() if shutdown_deadline is None else None
                if reason is not None:
                    stop_reason = reason
                    # A bare interrupt can leave the objective active and wake a replacement turn.
                    if goal.state == "active":
                        paused = app.call("thread/goal/set", {"threadId": thread_id, "status": "paused",
                                          "origin": "automatic"}, min(2.0, interrupt_grace))
                        goal.update(paused.get("goal"))
                        if goal.state != "paused":
                            raise RuntimeError("Unable to pause native Goal at the external deadline")
                    shutdown_deadline = time.monotonic() + interrupt_grace
                if len(goal.turns) <= prior_turns and shutdown_deadline is None and time.monotonic() >= first_turn_deadline:
                    raise TimeoutError("Native Goal did not start an automatic turn")

        try:
            app = _AppServer(self.command, workspace, trace_dir)
            initialization = {"clientInfo": {"name": "shape_harness", "title": "Shape Harness", "version": "0.1.0"}}
            if native_goal is not None or restricted:
                initialization["capabilities"] = {"experimentalApi": True}
            initialized = app.call("initialize", initialization, timeout())
            if restricted:
                codex_home = initialized.get("codexHome")
                if not isinstance(codex_home, str) or not Path(codex_home).is_absolute():
                    raise RuntimeError("Codex did not report an absolute credential directory")
                filesystem[str(Path(codex_home) / "auth.json")] = "deny"
                if request.get("managed_namespace", False):
                    if codex_home != "/session-home/codex-home":
                        raise RuntimeError("The managed launcher did not activate its private Codex home")
                    filesystem[str(Path(codex_home) / "tmp" / "arg0-linux")] = "read"
                    if "--codex-bin-dir" in self.command:
                        index = self.command.index("--codex-bin-dir") + 1
                        # Codex's sandbox alias resolves to the pinned executable.
                        filesystem[str(Path(self.command[index]).resolve(strict=True))] = "read"
            app.send({"method": "initialized", "params": {}})
            instructions = {"developerInstructions": native_goal} if first_user_message is not None else {}
            started = app.call("thread/start", {"cwd": str(workspace), "model": request["model"],
                               "approvalPolicy": "never", "ephemeral": False,
                               "config": config, **thread_policy, **instructions}, timeout())
            thread_id = started["thread"]["id"]
            if started.get("model") != request["model"]:
                raise RuntimeError("Effective model differs from explicitly requested model")
            if started.get("reasoningEffort", request["effort"]) != request["effort"]:
                raise RuntimeError("Effective reasoning effort differs from requested effort")
            if restricted and ((started.get("activePermissionProfile") or {}).get("id") != _RESTRICTED_PROFILE
                               or (started.get("sandbox") or {}).get("networkAccess") is not False
                               or started.get("approvalPolicy") != "never"):
                raise RuntimeError("Codex did not activate the requested restricted permission profile")
            if native_goal is not None:
                goal = _NativeGoal(thread_id, native_goal)
                status = follow_native_goal()
            else:
                next_prompt = request["prompt"]
                while True:
                    reason = limit_reason() if time_only else None
                    if reason is not None:
                        status, stop_reason = "budget_exhausted", reason
                        expired_before_turn = not submitted_turn
                        break
                    # A request sent immediately before expiry needs its server turn
                    # ID to interrupt the actual turn and account for its usage.
                    start_timeout = rpc_timeout if time_only else timeout()
                    completed_event = False
                    submitted_turn = True
                    turn = app.call("turn/start", {"threadId": thread_id, "cwd": str(workspace),
                                    "model": request["model"], "effort": request["effort"],
                                    "approvalPolicy": "never", **turn_policy,
                                    "input": [{"type": "text", "text": next_prompt}]}, start_timeout)
                    turn_id = turn["turn"]["id"]
                    if turn_id in turn_ids:
                        raise RuntimeError("Codex unexpectedly reused a turn ID")
                    turn_ids.append(turn_id)
                    while not completed_event:
                        try:
                            consume(app.event(0.05))
                        except queue.Empty:
                            pass
                        reason = limit_reason()
                        if reason is not None and stop_reason is None:
                            stop_reason = reason
                            if not completed_event:
                                interrupted_at = time.monotonic()
                                app.call("turn/interrupt", {"threadId": thread_id, "turnId": turn_id}, min(2.0, interrupt_grace))
                            else:
                                status = "budget_exhausted"
                        if interrupted_at is not None and time.monotonic() - interrupted_at >= interrupt_grace and not completed_event:
                            raise TimeoutError("Codex did not acknowledge interruption")
                    if status != "completed" or not continue_same_thread:
                        break
                    next_prompt = "Continue optimizing the complete workload in this workspace under the same instructions."
            # Drain notifications already in flight, including a final usage snapshot.
            drain_until = time.monotonic() + 0.2
            while time.monotonic() < drain_until:
                try:
                    consume(app.event(min(0.05, drain_until - time.monotonic())))
                except queue.Empty:
                    continue
                except RuntimeError as exc:
                    if "closed its protocol stream" in str(exc):
                        break
                    raise
            if not expired_before_turn and (usage is None or not usage_valid
                                            or (continue_same_thread and usage_turn_id != turn_id)
                                            or (goal is not None and not goal.usage_complete(usage_turn_id))):
                raise RuntimeError("Missing or invalid final token usage; attempt is not free")
            reason = limit_reason()
            if reason is not None and status == "completed" and goal is None:
                status, stop_reason = "budget_exhausted", reason
        except Exception as exc:
            if not submitted_turn and isinstance(exc, TimeoutError) and should_cancel():
                expired_before_turn = True
                status, stop_reason = "budget_exhausted", "operator_interrupt"
            elif time_only and isinstance(exc, TimeoutError) and not submitted_turn and limit_reason() == "active_time_limit":
                expired_before_turn = True
                status, stop_reason = "budget_exhausted", "active_time_limit"
            else:
                status, error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            if app is not None:
                try:
                    app.close()
                    # Recover any valid last observed usage even after an RPC error.
                    pending = list(app.backlog)
                    while not app.events.empty():
                        pending.append(app.events.get_nowait())
                    for message in pending:
                        if goal is not None or message.get("method") == "thread/tokenUsage/updated":
                            consume(message)
                except Exception as exc:
                    status, error = "error", f"Cleanup/accounting failure: {exc}"
        elapsed = time.monotonic() - began
        no_model_requested = expired_before_turn or not submitted_turn
        if no_model_requested:
            usage = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
        known = usage is not None and usage_valid
        if goal is not None:
            turn_ids = list(goal.turns)
            turn_id = turn_ids[-1] if turn_ids else None
            completed_event = goal.usage_complete(usage_turn_id)
        if status == "error" and stop_reason == "goal_complete":
            stop_reason = None
        result = {"status": status, "usage": usage if known else None,
                  "usage_known": known, "usage_complete": known and (no_model_requested or (completed_event and usage_turn_id == turn_id)),
                  "budget_tokens": _budget_tokens(usage) if known else None,
                  "thread_id": thread_id, "turn_id": turn_id, "error": error,
                  "stop_reason": stop_reason, "elapsed_seconds": elapsed,
                  "queue_seconds": min(elapsed, last_queue),
                  "active_seconds": (0.0 if first_user_message is not None and not submitted_turn
                                     else max(0.0, elapsed - min(elapsed, last_queue))),
                  "token_limit_overshoot": max(0, _budget_tokens(usage) - max_tokens) if known and max_tokens is not None else None,
                  "sandbox_policy": sandbox, "live_isolation_verified": False}
        if allow_subagents:
            result["usage_scope"] = "primary_thread"
        if time_only:
            result["elapsed_interval"] = [began, began + elapsed]
        if continue_same_thread or native_goal is not None:
            result["turn_ids"] = turn_ids
        if native_goal is not None:
            result["native_goal_status"] = goal.state if goal is not None else None
        if expired_before_turn:
            result["deadline_before_first_turn"] = True
        with (trace_dir / "backend-result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        return result
