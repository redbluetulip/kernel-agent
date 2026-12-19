"""Expose one trusted, materialized input to the existing isolated workload worker."""

from collections import defaultdict
import os
from pathlib import Path
import stat
import subprocess
from tempfile import TemporaryDirectory
import time

from candidate_worker import CandidateWorkerError
from justgoal_worker import WorkloadWorker, _STAGED_NAME, _workload_sandbox


class CachedWorkloadWorker(WorkloadWorker):
    """Accept cache cases containing an input path, original snapshots and scalars."""

    def __init__(self, candidate, *, staging_root: Path, profile=None, device="cuda"):
        super().__init__(candidate, profile=profile, device=device)
        self.staging_root = Path(staging_root).absolute()
        self.stage_seconds = defaultdict(float)

    def __enter__(self):
        self.staging_root.mkdir(parents=True, exist_ok=True)
        info = self.staging_root.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise CandidateWorkerError("Cached workload staging root must be a real directory")
        self.staging = TemporaryDirectory(prefix="justgoal-cached-workload-", dir=self.staging_root)
        root = Path(self.staging.name)
        visible = root / "visible"
        try:
            visible.mkdir()
            self._input_file = visible / _STAGED_NAME
            self._pending_input = root / _STAGED_NAME
            argv = _workload_sandbox(self.candidate, self.device, self.profiler, visible)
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

    def _publish_input(self, path):
        try:
            source = path.lstat()
            if not stat.S_ISREG(source.st_mode):
                raise CandidateWorkerError("Cached workload input must be a regular file")
            os.link(path, self._pending_input, follow_symlinks=False)
            linked = self._pending_input.lstat()
            if not stat.S_ISREG(linked.st_mode) or not os.path.samestat(source, linked):
                raise CandidateWorkerError("Cached workload input changed while being staged")
            self._pending_input.replace(self._input_file)
        except OSError as error:
            raise CandidateWorkerError(f"Could not link the cached workload input on the staging filesystem: {error}") from error
        finally:
            self._pending_input.unlink(missing_ok=True)

    def _perform(self, operation, case, **properties):
        if self.process is None:
            raise CandidateWorkerError("Workload worker has not started")
        scalars = dict(case.scalars)
        if any(value is not None and type(value) not in (int, float, bool) for value in scalars.values()):
            raise CandidateWorkerError("Cached workload scalars must be JSON scalar values")

        started = time.monotonic()
        try:
            self._publish_input(Path(case.input_path))
        finally:
            self.stage_seconds["input_staging"] += time.monotonic() - started

        # Pass scalars through the existing transport while the sandbox reads the staged file.
        # The original worker maps it per request and copies each tensor to fresh device storage.
        self._staged_tensors = {}
        self._has_staged_tensors = True
        started = time.monotonic()
        try:
            self._staged_snapshots = case.snapshots
            return super()._perform(operation, scalars, **properties)
        finally:
            self.stage_seconds["worker_" + operation] += time.monotonic() - started
            self._has_staged_tensors = False
            started = time.monotonic()
            self._input_file.unlink(missing_ok=True)
            self.stage_seconds["input_staging"] += time.monotonic() - started
