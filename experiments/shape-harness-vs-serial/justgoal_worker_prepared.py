"""Stage each checked input once while keeping retained file data off the worker mount."""

from collections import defaultdict
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from candidate_worker import CandidateWorkerError
from justgoal_worker import WorkloadWorker, _STAGED_NAME, _input_parts, _stage_file, _workload_sandbox


class PreparedWorkloadWorker(WorkloadWorker):
    def __init__(self, candidate, *, profile=None, device="cuda"):
        super().__init__(candidate, profile=profile, device=device)
        self.stage_seconds = defaultdict(float)
        self._timing_scalars = None

    def __enter__(self):
        self.staging = TemporaryDirectory(prefix="justgoal-workload-")
        root = Path(self.staging.name)
        visible = root / "visible"
        try:
            visible.mkdir()
            self._input_file = visible / _STAGED_NAME
            self._timing_file = root / "retained.safetensors"
            argv = _workload_sandbox(self.candidate, self.device, self.profiler, visible)
            self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except BaseException:
            self.staging.cleanup()
            raise
        return self

    def check(self, inputs, *, retain_for_timing=False):
        outputs, unchanged = super().check(inputs)
        if retain_for_timing and unchanged:
            if self._timing_scalars is not None:
                raise CandidateWorkerError("Discard the previous workload before retaining an input")
            _, scalars = _input_parts(inputs)
            os.replace(self._input_file, self._timing_file)
            self._timing_scalars = scalars
        return outputs, unchanged

    def discard_timing_input(self):
        if self._timing_scalars is not None:
            self._timing_file.unlink(missing_ok=True)
            self._timing_scalars = None

    def _perform(self, operation, inputs, **properties):
        if self.process is None:
            raise CandidateWorkerError("Workload worker has not started")
        started = time.monotonic()
        try:
            if inputs is None:
                if operation != "timing" or self._timing_scalars is None:
                    raise CandidateWorkerError("No retained input is available for timing")
                scalars = self._timing_scalars
                os.replace(self._timing_file, self._input_file)
                self._timing_scalars = None
            else:
                tensors, scalars = _input_parts(inputs)
                self._input_file.unlink(missing_ok=True)
                self._staged_snapshots = _stage_file(self._input_file, tensors)
        finally:
            self.stage_seconds["input_staging"] += time.monotonic() - started

        # The file is already present, so the original transport only sends scalar arguments.
        # The isolated worker still maps every request and makes a fresh device copy.
        self._staged_tensors = {}
        self._has_staged_tensors = True
        started = time.monotonic()
        try:
            return super()._perform(operation, scalars, **properties)
        finally:
            self._has_staged_tensors = False
            self.stage_seconds["worker_" + operation] += time.monotonic() - started
