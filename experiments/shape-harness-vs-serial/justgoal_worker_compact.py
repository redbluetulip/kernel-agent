"""Serve full and split immutable input cases through the frozen workload worker protocol."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import justgoal_worker
from candidate_worker import CandidateWorkerError, _measure_candidate
from justgoal_worker import (
    WorkloadWorker, _SANDBOX_INPUTS, _SANDBOX_WORKER, _STAGED_NAME, _WorkloadInputError,
    _byte_view, _capture_outputs, _snapshot, _workload_sandbox,
)


_INPUT_NAMES = (_STAGED_NAME, "inputs-overlay.safetensors")
_COMPACT_WORKER = "/justgoal_worker_compact.py"


def _compact_sandbox(candidate, device, profile, visible):
    argv = _workload_sandbox(candidate, device, profile, visible)
    boundary = argv.index("--")
    argv[argv.index(_SANDBOX_WORKER, boundary + 1)] = _COMPACT_WORKER
    argv[boundary:boundary] = ["--ro-bind", str(Path(__file__).resolve()), _COMPACT_WORKER]
    return argv


@contextmanager
def _measure(stages, name):
    started = time.monotonic()
    try:
        yield
    finally:
        stages[name] += time.monotonic() - started


class CompactWorkloadWorker(WorkloadWorker):
    """Expose one cached case containing one or two disjoint tensor files."""

    def __init__(self, candidate, *, staging_root: Path, profile=None, device="cuda"):
        super().__init__(candidate, profile=profile, device=device)
        self.staging_root = Path(staging_root).absolute()
        self.stage_seconds = defaultdict(float)

    def __enter__(self):
        self.staging_root.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(self.staging_root.lstat().st_mode):
            raise CandidateWorkerError("Compact workload staging root must be a real directory")
        self.staging = TemporaryDirectory(prefix="justgoal-compact-workload-", dir=self.staging_root)
        root = Path(self.staging.name)
        self.visible = root / "visible"
        try:
            self.visible.mkdir()
            argv = _compact_sandbox(self.candidate, self.device, self.profiler, self.visible)
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except BaseException:
            self.staging.cleanup()
            raise
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            return super().__exit__(exc_type, error, traceback)
        finally:
            self.process = None

    def _publish_inputs(self, paths):
        pending = tuple(self.visible.parent / name for name in _INPUT_NAMES[:len(paths)])
        try:
            for source, link in zip(paths, pending):
                info = source.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise CandidateWorkerError("Compact workload input must be a regular file")
                os.link(source, link, follow_symlinks=False)
                linked = link.lstat()
                if not stat.S_ISREG(linked.st_mode) or not os.path.samestat(info, linked):
                    raise CandidateWorkerError("Compact workload input changed while being staged")
            for link in pending:
                link.replace(self.visible / link.name)
        except OSError as error:
            raise CandidateWorkerError(f"Could not link compact workload input on the staging filesystem: {error}") from error
        finally:
            for link in pending:
                link.unlink(missing_ok=True)

    def _perform(self, operation, case, **properties):
        if self.process is None:
            raise CandidateWorkerError("Workload worker has not started")
        paths = tuple(Path(path) for path in case.input_paths)
        if len(paths) not in (1, 2):
            raise CandidateWorkerError("Compact workload requires one or two input files")
        scalars = dict(case.scalars)
        if any(value is not None and type(value) not in (int, float, bool) for value in scalars.values()):
            raise CandidateWorkerError("Compact workload scalars must be JSON scalar values")

        try:
            with _measure(self.stage_seconds, "input_staging"):
                self._publish_inputs(paths)
            # Reuse the original scalar-only transport for already staged tensors.
            self._staged_tensors = {}
            self._has_staged_tensors = True
            self._staged_snapshots = case.snapshots
            with _measure(self.stage_seconds, "worker_" + operation):
                return super()._perform(operation, scalars, input_count=len(paths), **properties)
        finally:
            self._has_staged_tensors = False
            with _measure(self.stage_seconds, "input_staging"):
                for name in _INPUT_NAMES:
                    (self.visible / name).unlink(missing_ok=True)


def _load_compact_inputs(count, device):
    from safetensors import SafetensorError, safe_open

    if type(count) is not int or count not in (1, 2):
        raise _WorkloadInputError("Invalid compact workload input count")
    try:
        with ExitStack() as stack:
            locations = {}
            for name in _INPUT_NAMES[:count]:
                path = _SANDBOX_INPUTS.with_name(name)
                staged = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
                for tensor_name in staged.keys():
                    if tensor_name in locations:
                        raise ValueError(f"Duplicate tensor in compact inputs: {tensor_name}")
                    locations[tensor_name] = staged
            return {name: locations[name].get_tensor(name).to(device=device, copy=True) for name in sorted(locations)}
    except (OSError, RuntimeError, ValueError, SafetensorError) as error:
        raise _WorkloadInputError(f"{type(error).__name__}: {error}") from error


def _request_compact_case(request, function, device):
    import torch
    from safetensors.torch import save

    inputs = _load_compact_inputs(request.get("input_count"), device)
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


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--serve":
        raise SystemExit("Use CompactWorkloadWorker to launch an isolated worker")
    # Reuse the frozen child loop, changing only its request handler in this process.
    justgoal_worker._request_case = _request_compact_case
    justgoal_worker._serve_workloads(sys.argv[2], sys.argv[3])
