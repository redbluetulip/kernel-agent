"""Run isolated candidates against large workloads staged in a read-only tensor file."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import weakref

from candidate_worker import (
    CandidateWorker,
    CandidateWorkerError,
    _FRAME,
    _METADATA_LIMIT,
    _host_tensor,
    _load_candidate,
    _measure_candidate,
    _sandbox,
    _write_frame,
)


_STAGED_NAME = "inputs.safetensors"
_SANDBOX_INPUTS = Path("/workload-inputs") / _STAGED_NAME
_SANDBOX_WORKER = "/justgoal_worker.py"
_OUTPUT_LIMIT = 128 * 1024 * 1024
_DTYPES = {
    "bool": "BOOL", "uint8": "U8", "int8": "I8", "int16": "I16", "int32": "I32", "int64": "I64",
    "bfloat16": "BF16", "float16": "F16", "float32": "F32", "float64": "F64",
    "float8_e4m3fn": "F8_E4M3", "float8_e5m2": "F8_E5M2",
}


class WorkloadCandidateError(CandidateWorkerError):
    def __init__(self, message, *, kind):
        super().__init__(message)
        self.kind = kind


class _WorkloadInputError(CandidateWorkerError):
    pass


def _byte_view(tensor):
    import torch

    return memoryview(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy())


def _snapshot(tensor, view):
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": hashlib.sha256(view).hexdigest()}


def _read_workload_frame(stream, *, tensor_limit):
    prefix = stream.read(_FRAME.size)
    if not prefix:
        return None
    if len(prefix) != _FRAME.size:
        raise CandidateWorkerError("Truncated workload worker frame")
    header_size, tensor_size = _FRAME.unpack(prefix)
    if not 0 < header_size <= _METADATA_LIMIT or tensor_size > tensor_limit:
        raise CandidateWorkerError("Invalid workload worker frame size")
    header = stream.read(header_size)
    tensors = stream.read(tensor_size)
    if len(header) != header_size or len(tensors) != tensor_size:
        raise CandidateWorkerError("Truncated workload worker frame")
    value = json.loads(header)
    if not isinstance(value, dict):
        raise CandidateWorkerError("Invalid workload worker metadata")
    return value, tensors


def _stage_file(target, tensors):
    header = {}
    end = 0
    for name, tensor in tensors.items():
        size = tensor.numel() * tensor.element_size()
        header[name] = {"dtype": _DTYPES[str(tensor.dtype).removeprefix("torch.")],
                        "shape": list(tensor.shape), "data_offsets": [end, end + size]}
        end += size

    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    encoded += b" " * (-len(encoded) % 8)
    snapshots = {}
    pending = target.with_suffix(".partial")
    try:
        with pending.open("xb") as stream:
            stream.write(struct.pack("<Q", len(encoded)))
            stream.write(encoded)
            for name, tensor in tensors.items():
                # Write directly from the tensor's CPU buffer. A MoE case alone has >1 GiB of input.
                view = _byte_view(tensor)
                stream.write(view)
                snapshots[name] = _snapshot(tensor, view)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    return snapshots


def _input_parts(inputs):
    import torch

    tensors, scalars = {}, {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.is_contiguous():
            tensors[name] = value
        elif value is None or type(value) in (bool, int, float):
            scalars[name] = value
        else:
            raise CandidateWorkerError(f"Expected a contiguous CPU tensor or scalar for {name}")
    return tensors, scalars


def _workload_sandbox(candidate, device, profile, staging):
    argv = _sandbox(candidate, device, profile)
    boundary = argv.index("--")
    argv[argv.index("/candidate_worker.py", boundary + 1)] = _SANDBOX_WORKER
    argv[boundary:boundary] = ["--ro-bind", str(Path(__file__).resolve()), _SANDBOX_WORKER,
                               "--ro-bind", str(staging), str(_SANDBOX_INPUTS.parent)]
    return argv


class WorkloadWorker(CandidateWorker):
    """Submit immutable, contiguous CPU input tensors and scalar arguments."""

    def __init__(self, candidate, *, profile=None, device="cuda"):
        super().__init__(candidate, profile=profile, device=device)
        self.staging = None
        self._staged_tensors = {}
        self._staged_snapshots = {}
        self._has_staged_tensors = False

    def __enter__(self):
        self.staging = TemporaryDirectory(prefix="justgoal-workload-")
        try:
            argv = _workload_sandbox(self.candidate, self.device, self.profiler, self.staging.name)
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except BaseException:
            self.staging.cleanup()
            raise
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            return super().__exit__(exc_type, error, traceback)
        finally:
            self.staging.cleanup()

    def _perform(self, operation, inputs, **properties):
        if self.process is None:
            raise CandidateWorkerError("Workload worker has not started")
        tensors, scalars = _input_parts(inputs)
        same_tensors = (self._has_staged_tensors and tensors.keys() == self._staged_tensors.keys()
                        and all(self._staged_tensors[name]() is tensor for name, tensor in tensors.items()))
        if not same_tensors:
            path = Path(self.staging.name) / _STAGED_NAME
            # Release the old case before writing its successor. The previous request has finished.
            path.unlink(missing_ok=True)
            self._has_staged_tensors = False
            self._staged_snapshots = _stage_file(path, tensors)
            self._staged_tensors = {name: weakref.ref(tensor) for name, tensor in tensors.items()}
            self._has_staged_tensors = True
        try:
            _write_frame(self.process.stdin, {"operation": operation, "scalars": scalars, **properties})
            reply = _read_workload_frame(self.process.stdout, tensor_limit=_OUTPUT_LIMIT)
        except (OSError, ValueError) as error:
            raise CandidateWorkerError(f"Workload worker transport failed: {error}") from error
        if reply is None:
            raise CandidateWorkerError("Workload worker exited without a response")
        metadata, data = reply
        if metadata.get("status") == "input_error":
            raise CandidateWorkerError(f"Workload worker could not load staged inputs: {str(metadata.get('error'))[:4096]}")
        if metadata.get("status") == "error" and metadata.get("kind") in ("oom", "candidate_error"):
            kind = metadata["kind"]
            raise WorkloadCandidateError(str(metadata.get("error", "invalid response"))[:4096], kind=kind)
        if metadata.get("status") != "ok":
            raise CandidateWorkerError("Invalid workload worker response status")
        peak = metadata.get("peak_allocated_mib")
        if type(peak) not in (int, float) or not math.isfinite(peak) or peak < 0:
            raise CandidateWorkerError("Invalid workload worker CUDA memory diagnostic")
        self.peak_allocated_mib = max(self.peak_allocated_mib, peak)
        return metadata, data

    def check(self, inputs):
        from safetensors.torch import load

        metadata, data = self._perform("check", inputs)
        count = metadata.get("output_count")
        if type(count) is not int or count not in (0, 1, 2):
            raise CandidateWorkerError("Invalid workload candidate output count")
        tensors = load(data)
        names = [f"output.{i}" for i in range(count)]
        if tensors.keys() - set(names):
            raise CandidateWorkerError("Unexpected workload candidate output names")
        unchanged = metadata.get("input_snapshots") == self._staged_snapshots
        return tuple(tensors.get(name) for name in names), unchanged

    def timing(self, inputs, count=10):
        reply, data = self._perform("timing", inputs, count=count)
        values = reply.get("samples_us")
        if (data or not isinstance(values, list) or len(values) != count
                or any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in values)):
            raise CandidateWorkerError("Invalid workload candidate timing samples")
        return values

    def profile(self, inputs):
        if self.profiler is None:
            raise CandidateWorkerError("NCU is not configured for this worker")
        _, data = self._perform("profile", inputs)
        if data:
            raise CandidateWorkerError("Unexpected tensor bytes in profiler response")
        self.profile_requested = True


def _capture_outputs(actual, device, torch):
    if isinstance(actual, torch.Tensor):
        actual = (actual,)
    if not isinstance(actual, (tuple, list)) or len(actual) not in (1, 2):
        return 0, {}
    tensors = {f"output.{i}": value for i, value in enumerate(actual)
               if isinstance(value, torch.Tensor) and value.device.type == device}
    size = sum(value.numel() * value.element_size() for value in tensors.values())
    if size > _OUTPUT_LIMIT - 4096:
        raise CandidateWorkerError("Candidate outputs exceed the workload byte limit")
    return len(actual), {name: _host_tensor(value) for name, value in tensors.items()}


def _request_case(request, function, device):
    import torch
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save

    try:
        with safe_open(_SANDBOX_INPUTS, framework="pt", device="cpu") as staged:
            inputs = {name: staged.get_tensor(name).to(device=device, copy=True) for name in staged.keys()}
    except (OSError, RuntimeError, ValueError, SafetensorError) as error:
        raise _WorkloadInputError(f"{type(error).__name__}: {error}") from error
    inputs.update(request["scalars"])
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    operation = request["operation"]
    if operation == "check":
        actual = function(**inputs)
        sync()
        count, outputs = _capture_outputs(actual, device, torch)
        snapshots = {name: _snapshot(tensor, _byte_view(tensor.detach().to("cpu")))
                     for name, tensor in inputs.items() if isinstance(tensor, torch.Tensor)}
        return {"output_count": count, "input_snapshots": snapshots}, save(outputs)
    if operation == "timing":
        count = request["count"]
        if device != "cuda" or type(count) is not int or not 1 <= count <= 20:
            raise CandidateWorkerError("Invalid workload worker timing request")
        return {"samples_us": _measure_candidate(function, inputs, count, torch)}, b""
    if operation == "profile":
        if device != "cuda":
            raise CandidateWorkerError("Profiling requires a CUDA worker")
        for _ in range(3):
            function(**inputs)
        sync()
        profiler = torch.cuda.cudart()
        profiler.cudaProfilerStart()
        try:
            function(**inputs)
            sync()
        finally:
            profiler.cudaProfilerStop()
        return {}, b""
    raise CandidateWorkerError("Unrecognized workload worker operation")


def _candidate_failure(error, torch):
    kind = "oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "candidate_error"
    return {"status": "error", "kind": kind, "error": f"{type(error).__name__}: {error}"[:4096]}


def _serve_workloads(candidate, device):
    import torch

    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    source = Path("/tmp/candidate")
    shutil.copytree("/candidate-snapshot", source)
    os.chdir(source)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    load_failure = None
    try:
        function = _load_candidate(source / candidate)
    except Exception as error:
        load_failure = _candidate_failure(error, torch)
    while (frame := _read_workload_frame(sys.stdin.buffer, tensor_limit=0)) is not None:
        request, _ = frame
        if load_failure is not None:
            if device == "cuda":
                torch.cuda.empty_cache()
            _write_frame(protocol, load_failure)
            continue
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                metadata, payload = _request_case(request, function, device)
            metadata["status"] = "ok"
            metadata["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
        except _WorkloadInputError as error:
            metadata = {"status": "input_error", "error": str(error)[:4096]}
            payload = b""
        except Exception as error:
            metadata = _candidate_failure(error, torch)
            payload = b""
        if device == "cuda":
            torch.cuda.empty_cache()
        _write_frame(protocol, metadata, payload)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--serve":
        raise SystemExit("Use WorkloadWorker to launch an isolated worker")
    _serve_workloads(sys.argv[2], sys.argv[3])
