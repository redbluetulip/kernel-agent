"""Isolated execution of an evaluated candidate, with data-only pipe IPC."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
from pathlib import Path


_FRAME = struct.Struct("!II")
_METADATA_LIMIT = 64 * 1024
_TENSOR_LIMIT = 512 * 1024 * 1024


class CandidateWorkerError(RuntimeError):
    pass


def _write_frame(stream, metadata, tensors=b""):
    header = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode()
    if not 0 < len(header) <= _METADATA_LIMIT or len(tensors) > _TENSOR_LIMIT:
        raise CandidateWorkerError("Candidate worker frame exceeds its size limit")
    stream.write(_FRAME.pack(len(header), len(tensors)))
    stream.write(header)
    stream.write(tensors)
    stream.flush()


def _read_frame(stream):
    prefix = stream.read(_FRAME.size)
    if not prefix:
        return None
    if len(prefix) != _FRAME.size:
        raise CandidateWorkerError("Truncated candidate worker frame")
    header_size, tensor_size = _FRAME.unpack(prefix)
    if not 0 < header_size <= _METADATA_LIMIT or tensor_size > _TENSOR_LIMIT:
        raise CandidateWorkerError("Invalid candidate worker frame size")
    header = stream.read(header_size)
    tensors = stream.read(tensor_size)
    if len(header) != header_size or len(tensors) != tensor_size:
        raise CandidateWorkerError("Truncated candidate worker frame")
    value = json.loads(header)
    if not isinstance(value, dict):
        raise CandidateWorkerError("Invalid candidate worker metadata")
    return value, tensors


def _profile_command(profile):
    executable, launch_cap, staging = profile
    ncu = Path(executable)
    if not ncu.is_absolute() or not ncu.is_file() or not os.access(ncu, os.X_OK):
        raise CandidateWorkerError("NCU requires an absolute executable path")
    if type(launch_cap) is not int or launch_cap <= 0:
        raise CandidateWorkerError("NCU launch cap must be a positive integer")
    staging = Path(staging).absolute()
    info = staging.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or info.st_mode & 0o022 or any(staging.iterdir())):
        raise CandidateWorkerError("NCU requires a fresh private artifact directory")
    mounts = ["--ro-bind", str(ncu.parent), str(ncu.parent),
              "--bind", str(staging), "/profile-artifacts"]
    command = [
        str(ncu), "--profile-from-start", "off", "--target-processes", "application-only",
        "--set", "basic", "--launch-count", str(launch_cap), "--export", "/profile-artifacts/profile",
        "--log-file", "/profile-artifacts/collector.log",
    ]
    return mounts, command


def _sandbox(candidate, device, profile):
    if sys.platform != "linux" or os.environ.get("WSL_DISTRO_NAME") != "HISTORICAL_WSL":
        raise CandidateWorkerError("Candidate workers require HISTORICAL_WSL")
    python = Path(sys.executable)
    runtime = Path(sys.prefix)
    argv = [
        "/usr/bin/bwrap", "--die-with-parent", "--unshare-user", "--unshare-pid",
        "--unshare-net", "--unshare-ipc", "--unshare-uts", "--cap-drop", "ALL",
        "--clearenv", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--tmpfs", "/home", "--tmpfs", "/run", "--dir", "/root", "--dir", "/etc",
    ]
    for path in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ld.so.cache"):
        if Path(path).exists():
            argv.extend(("--ro-bind", path, path))
    if not runtime.is_relative_to("/usr"):
        argv.extend(("--ro-bind", str(runtime), str(runtime)))
    for name in ("safetensors", "packaging"):
        package = importlib.util.find_spec(name)
        if package is None or not package.submodule_search_locations:
            raise CandidateWorkerError(f"{name} is required by the candidate worker")
        location = Path(next(iter(package.submodule_search_locations))).resolve(strict=True)
        argv.extend(("--ro-bind", str(location), f"/worker-deps/{name}"))
    argv.extend((
        "--ro-bind", str(candidate.parent), "/candidate-snapshot",
        "--ro-bind", str(Path(__file__).resolve()), "/candidate_worker.py",
        "--setenv", "HOME", "/tmp",
        "--setenv", "USER", "candidate-worker",
        "--setenv", "LOGNAME", "candidate-worker",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PATH", f"{python.parent}:/usr/local/cuda-12.6/bin:/usr/bin:/bin",
        "--setenv", "PYTHONPATH", "/worker-deps",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    ))
    libraries = "/usr/lib/wsl/lib:/usr/local/cuda-12.6/lib64"
    if device == "cuda":
        argv.extend(("--dev-bind", "/dev/dxg", "/dev/dxg",
                     "--setenv", "CUDA_VISIBLE_DEVICES", "0",
                     "--setenv", "CUDA_HOME", "/usr/local/cuda-12.6"))
    command = [str(python), "-B", "/candidate_worker.py", "--serve", candidate.name, device]
    if profile is not None:
        # Keep Nsight's process tracking and transport inside the same namespace as CUDA.
        mounts, profiler = _profile_command(profile)
        argv.extend(mounts)
        command = profiler + command
    argv.extend(("--setenv", "LD_LIBRARY_PATH", libraries, "--chdir", "/tmp", "--", *command))
    return argv


def _split_inputs(inputs):
    import torch

    tensors = {}
    scalars = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            tensors[name] = value.detach().to("cpu").contiguous()
        elif value is None or type(value) in (bool, int, float):
            scalars[name] = value
        else:
            raise CandidateWorkerError(f"Unsupported value for candidate input {name}")
    return tensors, scalars


class CandidateWorker:
    def __init__(self, candidate, *, profile: tuple[str, int, Path] | None = None, device="cuda"):
        candidate = Path(candidate)
        if candidate.is_symlink() or not candidate.is_file() or device not in ("cuda", "cpu"):
            raise ValueError("Expected regular candidate source and a supported device")
        self.candidate = candidate.resolve(strict=True)
        self.device = device
        self.profiler = profile
        self.profile_requested = False
        self.peak_allocated_mib = 0.0
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            _sandbox(self.candidate, self.device, self.profiler),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            code = self.process.wait(timeout=30 if self.profiler is not None else 3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
            if exc_type is None:
                raise CandidateWorkerError("Candidate worker did not exit after request stream closure")
        else:
            if exc_type is None and self.profile_requested and code:
                raise CandidateWorkerError(f"NCU worker exited with status {code}")
        finally:
            self.process.stdout.close()

    def _request(self, operation, tensors, scalars, **properties):
        from safetensors.torch import save

        if self.process is None:
            raise CandidateWorkerError("Candidate worker has not started")
        try:
            _write_frame(self.process.stdin, {"operation": operation, "scalars": scalars, **properties}, save(tensors))
            reply = _read_frame(self.process.stdout)
        except (OSError, ValueError) as error:
            raise CandidateWorkerError(f"Candidate worker transport failed: {error}") from error
        if reply is None:
            raise CandidateWorkerError("Candidate worker exited without a response")
        metadata, data = reply
        if metadata.get("status") != "ok":
            raise CandidateWorkerError(f"Candidate worker failed: {str(metadata.get('error', 'invalid response'))[:4096]}")
        peak = metadata.get("peak_allocated_mib")
        if type(peak) not in (int, float) or not math.isfinite(peak) or peak < 0:
            raise CandidateWorkerError("Invalid worker CUDA memory diagnostic")
        self.peak_allocated_mib = max(self.peak_allocated_mib, peak)
        return metadata, data

    def check(self, inputs):
        import torch
        from safetensors.torch import load

        originals, scalars = _split_inputs(inputs)
        metadata, data = self._request("check", originals, scalars)
        returned = load(data)
        unchanged = all(
            (other := returned.get(f"input.{name}")) is not None
            and other.shape == original.shape and other.dtype == original.dtype
            and torch.equal(other, original)
            for name, original in originals.items()
        )
        count = metadata.get("output_count")
        if type(count) is not int or count not in (0, 2):
            raise CandidateWorkerError("Invalid candidate output count")
        allowed = {f"input.{name}" for name in originals} | {f"output.{i}" for i in range(count)}
        if returned.keys() - allowed:
            raise CandidateWorkerError("Unexpected candidate worker tensor names")
        actual = [
            value.to(self.device) if (value := returned.get(f"output.{i}")) is not None else None
            for i in range(count)
        ]
        return tuple(actual), unchanged

    def timing(self, inputs, count=10):
        tensors, scalars = _split_inputs(inputs)
        reply, data = self._request("timing", tensors, scalars, count=count)
        values = reply.get("samples_us")
        if (data or not isinstance(values, list) or len(values) != count
                or any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in values)):
            raise CandidateWorkerError("Invalid candidate timing samples")
        return values

    def profile(self, inputs):
        if self.profiler is None:
            raise CandidateWorkerError("NCU is not configured for this worker")
        tensors, scalars = _split_inputs(inputs)
        _, data = self._request("profile", tensors, scalars)
        if data:
            raise CandidateWorkerError("Unexpected tensor bytes in profiler response")
        self.profile_requested = True


def _load_candidate(file):
    spec = importlib.util.spec_from_file_location("candidate", file)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(file.parent))
    spec.loader.exec_module(module)
    return module.run


def _host_tensor(value):
    # Independent storage also supports aliased candidate outputs on the wire.
    return value.detach().to(device="cpu", copy=True).contiguous()


def _measure_candidate(function, inputs, count, torch):
    for _ in range(3):
        function(**inputs)
    torch.cuda.synchronize()
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    samples = []
    for _ in range(count):
        flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function(**inputs)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000)
    return samples


def _serve(candidate, device):
    import torch
    from safetensors.torch import load, save

    # Route candidate and compiler diagnostics away from the reply pipe.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    source = Path("/tmp/candidate")
    shutil.copytree("/candidate-snapshot", source)
    os.chdir(source)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    function = _load_candidate(source / candidate)
    synchronize = torch.cuda.synchronize if device == "cuda" else lambda: None
    while (frame := _read_frame(sys.stdin.buffer)) is not None:
        request, data = frame
        try:
            args = {name: value.to(device) for name, value in load(data).items()}
            args.update(request["scalars"])
            operation = request["operation"]
            metadata = {"status": "ok"}
            payload = b""
            if operation == "check":
                actual = function(**args)
                synchronize()
                snapshots = {f"input.{name}": _host_tensor(value)
                             for name, value in args.items() if isinstance(value, torch.Tensor)}
                count = 2 if isinstance(actual, (list, tuple)) and len(actual) == 2 else 0
                for index in range(count):
                    value = actual[index]
                    if isinstance(value, torch.Tensor) and value.device.type == device:
                        snapshots[f"output.{index}"] = _host_tensor(value)
                payload = save(snapshots)
                metadata["output_count"] = count
            elif operation == "timing":
                count = request["count"]
                if device != "cuda" or type(count) is not int or not 1 <= count <= 20:
                    raise CandidateWorkerError("Invalid worker timing request")
                metadata["samples_us"] = _measure_candidate(function, args, count, torch)
            elif operation == "profile":
                if device != "cuda":
                    raise CandidateWorkerError("Profiling requires a CUDA worker")
                for _ in range(3):
                    function(**args)
                synchronize()
                profiler = torch.cuda.cudart()
                profiler.cudaProfilerStart()
                try:
                    function(**args)
                    synchronize()
                finally:
                    profiler.cudaProfilerStop()
            else:
                raise CandidateWorkerError("Unrecognized candidate worker operation")
            metadata["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
            _write_frame(protocol, metadata, payload)
        except Exception as error:
            _write_frame(protocol, {"status": "error", "error": f"{type(error).__name__}: {error}"[:4096]})


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--serve":
        raise SystemExit("Use CandidateWorker to launch an isolated worker")
    _serve(sys.argv[2], sys.argv[3])
