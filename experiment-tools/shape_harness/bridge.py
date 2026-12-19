"""Network-free, serial evaluation requests from a Codex workspace.

The controller owns the callback and candidate path. Requests cannot select a
different evaluator, shape subset, seed, output path, or private source directory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid


def _metadata(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("IPC links/reparse points are not allowed")
    return info


class _Directory:
    """Anchor POSIX operations with dir_fd; prevent Windows directory replacement."""

    def __init__(self, path):
        self.path = Path(path)
        self.fd = None
        self.handle = None
        info = _metadata(self.path)
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("IPC directory required")
        self.identity = (info.st_dev, info.st_ino)
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            self.kernel.CreateFileW.restype = wintypes.HANDLE
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.kernel.CloseHandle.restype = wintypes.BOOL
            # No FILE_SHARE_DELETE: an agent cannot rename/replace this directory
            # while the bridge is running. OPEN_REPARSE_POINT avoids following it.
            self.handle = self.kernel.CreateFileW(str(self.path), 0x80, 0x1 | 0x2, None, 3,
                                                  0x02000000 | 0x00200000, None)
            if self.handle == ctypes.c_void_p(-1).value:
                self.handle = None
                raise ctypes.WinError(ctypes.get_last_error())
            self.check()
        else:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            opened = os.fstat(self.fd)
            if (opened.st_dev, opened.st_ino) != self.identity:
                self.close()
                raise ValueError("IPC directory changed while opening")

    def check(self):
        current = _metadata(self.path)
        if (current.st_dev, current.st_ino) != self.identity:
            raise ValueError("IPC directory replaced")

    def names(self):
        self.check()
        return os.listdir(self.fd if self.fd is not None else self.path)

    def read(self, name, limit):
        if Path(name).name != name:
            raise ValueError("Invalid IPC name")
        self.check()
        if self.fd is not None:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
            before = None
        else:
            before = _metadata(self.path / name)
            descriptor = os.open(self.path / name, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        with os.fdopen(descriptor, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or not 0 < opened.st_size <= limit:
                raise ValueError("Invalid IPC message file")
            if before is not None and (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise ValueError("IPC file changed while opening")
            data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError("IPC message exceeds size limit")
            return json.loads(data)

    def write(self, name, value):
        self.write_bytes(name, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def write_bytes(self, name, data):
        if Path(name).name != name:
            raise ValueError("Invalid IPC name")
        self.check()
        if len(data) > 8 * 1024 * 1024:
            raise ValueError("IPC response exceeds size limit")
        temporary = uuid.uuid4().hex + ".tmp"
        descriptor = None
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            descriptor = os.open(temporary if self.fd is not None else self.path / temporary,
                                 flags, 0o600, **({"dir_fd": self.fd} if self.fd is not None else {}))
            with os.fdopen(descriptor, "wb") as stream:
                descriptor = None
                stream.write(data)
            if self.fd is not None:
                os.replace(temporary, name, src_dir_fd=self.fd, dst_dir_fd=self.fd)
            else:
                self.check()
                os.replace(self.path / temporary, self.path / name)
        finally:
            if descriptor is not None:
                os.close(descriptor)
            try:
                if self.fd is not None:
                    os.unlink(temporary, dir_fd=self.fd)
                else:
                    (self.path / temporary).unlink()
            except FileNotFoundError:
                pass

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


_CLIENT = r'''"""Evaluate the fixed candidate/ bundle on the complete workload."""
import argparse
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import uuid


def read(path, limit):
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or getattr(before, "st_file_attributes", 0) & 0x400:
        raise ValueError("IPC response links are not allowed")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("IPC file changed")
        if not stat.S_ISREG(opened.st_mode) or not 0 < opened.st_size <= limit:
            raise ValueError("Invalid IPC response")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("IPC response exceeds size limit")
        return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("operation", nargs="?", choices=("evaluate", "check", "profile", "recommend"), default="evaluate")
    parser.add_argument("candidate_id", nargs="?")
    parser.add_argument("--shape", help="Assigned shape to check or profile")
    parser.add_argument("--workload", help="Optional workload UUID within the checked shape")
    args = parser.parse_args()
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("timeout must be finite and positive")
    directory = Path(__file__).resolve().parent / ".harness-ipc"
    metadata = directory.lstat()
    if stat.S_ISLNK(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
        raise ValueError("IPC directory links are not allowed")
    state = read(directory / "state.json", 4096)
    if state.get("active") is not True:
        raise RuntimeError("Evaluation service is not active")
    payload = {"op": args.operation}
    if args.operation == "check":
        if not args.shape or args.candidate_id is not None:
            parser.error("check takes --shape SHAPE_ID and optionally --workload UUID")
        payload["shape"] = args.shape
        if args.workload is not None:
            payload["workload"] = args.workload
    elif args.operation == "profile":
        if not args.shape or args.candidate_id is not None or args.workload is not None:
            parser.error("profile takes --shape SHAPE_ID")
        payload["shape"] = args.shape
    elif args.operation == "recommend":
        if not args.candidate_id or args.shape is not None or args.workload is not None:
            parser.error("recommend takes a candidate ID")
        payload["candidate_id"] = args.candidate_id
    elif args.shape is not None or args.candidate_id is not None or args.workload is not None:
        parser.error("evaluate always uses the complete workload and current candidate")
    if args.operation not in state.get("operations", ["evaluate"]):
        parser.error("requested operation is not enabled in this run")
    ident = uuid.uuid4().hex
    temporary = directory / (ident + ".tmp")
    request = directory / (ident + ".request.json")
    response = directory / (ident + ".response.json")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream)
    os.replace(temporary, request)
    timeout = args.timeout if args.timeout is not None else state.get("client_timeout_seconds", 86400)
    deadline = time.monotonic() + timeout if timeout is not None else None
    while deadline is None or time.monotonic() < deadline:
        try:
            result = read(response, 8 * 1024 * 1024)
        except FileNotFoundError:
            if read(directory / "state.json", 4096).get("active") is not True:
                raise RuntimeError("Evaluation service stopped")
            time.sleep(0.05)
            continue
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if args.operation == "profile":
            return 0 if result.get("profile_status") == "collected" and result.get("profile_csv") else 1
        if args.operation == "recommend":
            return 0 if result.get("status") == "ok" else 1
        return 0 if result.get("all_pass") is True else 1
    raise TimeoutError("Evaluator response timed out; controller retains pending evaluation")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(json.dumps({"status": "error", "all_pass": False, "error": str(error)}))
        sys.exit(1)
'''


class EvaluationBridge:
    def __init__(self, workspace: Path, callback, *, time_only=False, profile=None, recommend=None, check=None):
        self.workspace = Path(workspace).absolute()
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback
        self.profile = profile
        self.recommend = recommend
        self.check = check
        self.time_only = time_only
        self._stop = threading.Event()
        self._thread = None
        self._directory = None
        self._handled = set()
        self.last_error = None

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Bridge already started")
        if self._stop.is_set():
            raise RuntimeError("Closed bridge cannot restart")
        if not stat.S_ISDIR(_metadata(self.workspace).st_mode):
            raise ValueError("Workspace directory required")
        candidate = self.workspace / "candidate"
        if not stat.S_ISDIR(_metadata(candidate).st_mode):
            raise ValueError("workspace/candidate directory required")
        ipc = self.workspace / ".harness-ipc"
        ipc.mkdir(mode=0o700)  # Never silently replace a prior bridge/session.
        try:
            self._directory = _Directory(ipc)
            with (self.workspace / "evaluate.py").open("x", encoding="utf-8") as stream:
                stream.write(_CLIENT)
            service = {"active": True, "transport": "file", "candidate": "candidate"}
            optional = [name for name in ("profile", "recommend", "check") if getattr(self, name) is not None]
            if optional:
                service["operations"] = ["evaluate", *optional]
            if self.time_only:
                service["client_timeout_seconds"] = None
            self._directory.write("state.json", service)
            self._thread = threading.Thread(target=self._run, name="shape-evaluation-bridge", daemon=False)
            self._thread.start()
        except BaseException:
            if self._directory is not None:
                self._directory.close()
                self._directory = None
            raise
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                names = sorted(self._directory.names())
                for name in names:
                    if self._stop.is_set():
                        break
                    if not re.fullmatch(r"[0-9a-f]{32}\.request\.json", name) or name in self._handled:
                        continue
                    self._handled.add(name)
                    try:
                        request = self._directory.read(name, 4096)
                        callback, args = self._operation(request)
                        # Callback must independently freeze/check the bundle,
                        # because the model is permitted to edit its contents.
                        if callback is not self.recommend and not stat.S_ISDIR(_metadata(self.workspace / "candidate").st_mode):
                            raise ValueError("Invalid candidate directory")
                    except (OSError, ValueError, TypeError):
                        response = {"status": "error", "all_pass": False, "error": "invalid_evaluation_request"}
                    else:
                        try:
                            response = callback(*args)
                            if callback is self.profile:
                                response, csv = response
                                if csv is not None:
                                    filename = name.replace(".request.json", ".profile.csv")
                                    self._directory.write_bytes(filename, csv)
                                    response["profile_csv"] = ".harness-ipc/" + filename
                            if not isinstance(response, dict):
                                raise ValueError("Callback result must be an object")
                            # Validate before touching the response file.
                            encoded = json.dumps(response, allow_nan=False).encode("utf-8")
                            if len(encoded) > 8 * 1024 * 1024:
                                raise ValueError("Callback result exceeds size limit")
                        except Exception as error:
                            self.last_error = error
                            response = {"status": "error", "all_pass": False,
                                        "error": "evaluation_callback_failed", "error_type": type(error).__name__}
                    self._directory.write(name.replace(".request.json", ".response.json"), response)
                self._stop.wait(0.025)
        except Exception as error:
            self.last_error = error
            self._stop.set()
        finally:
            try:
                self._directory.write("state.json", {"active": False, "transport": "file"})
            except (OSError, ValueError):
                pass

    def _operation(self, request):
        if request == {"op": "evaluate"}:
            return self.callback, ()
        if not isinstance(request, dict):
            raise ValueError("Invalid operation")
        if (self.check is not None and request.get("op") == "check"
                and request.keys() in ({"op", "shape"}, {"op", "shape", "workload"})):
            shape, workload = request["shape"], request.get("workload")
            if (isinstance(shape, str) and shape and
                    ("workload" not in request or isinstance(workload, str) and workload)):
                return self.check, (shape, workload)
        if self.profile is not None and request.keys() == {"op", "shape"} and request["op"] == "profile":
            shape = request["shape"]
            if isinstance(shape, str) and shape:
                return self.profile, (shape,)
        if self.recommend is not None and request.keys() == {"op", "candidate_id"} and request["op"] == "recommend":
            candidate = request["candidate_id"]
            if isinstance(candidate, str) and re.fullmatch(r"c-[0-9a-f]{64}", candidate):
                return self.recommend, (candidate,)
        raise ValueError("Invalid operation")

    def stop_accepting(self):
        """Stop new callbacks without waiting for an already running evaluation."""
        self._stop.set()

    def close(self, timeout=5.0):
        """Stop accepting work, then join. Cancel an active evaluator beforehand.

        A running Python callback cannot safely be killed. If it does not finish
        within timeout, this raises while retaining its anchored IPC directory.
        Call close again after cancellation/completion to release the handles.
        """
        self.stop_accepting()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                raise TimeoutError("Evaluation callback is still running; cancel its evaluator then close again")
        if self._directory is not None:
            self._directory.close()
            self._directory = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
