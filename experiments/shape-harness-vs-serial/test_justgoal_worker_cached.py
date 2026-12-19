"""CPU tests for cache staging and the existing isolated worker protocol."""

import errno
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from candidate_worker import CandidateWorkerError, _write_frame
from justgoal_worker import WorkloadCandidateError, _STAGED_NAME
from justgoal_worker_cached import CachedWorkloadWorker


class CachedWorkloadWorkerTest(unittest.TestCase):
    def test_requests_expose_only_the_current_input_and_keep_snapshot_checks(self):
        response = io.BytesIO()
        memory = {"status": "ok", "peak_allocated_mib": 0}
        _write_frame(response, {**memory, "output_count": 1, "input_snapshots": {"x": "first"}})
        _write_frame(response, {"status": "error", "kind": "candidate_error", "error": "test failure"})
        _write_frame(response, {**memory, "samples_us": [3.0]})
        _write_frame(response, {**memory, "output_count": 1, "input_snapshots": {"x": "modified"}})
        _write_frame(response, memory)
        response.seek(0)

        process = Mock(stdin=io.BytesIO(), stdout=response)
        process.wait.return_value = 0
        sandbox = Mock(return_value=["fixture"])
        safetensors = SimpleNamespace(load=lambda _: {"output.0": "output"})
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate.py"
            candidate.touch()
            first_path, second_path = root / "first", root / "second"
            first_path.write_bytes(b"first input")
            second_path.write_bytes(b"second input")
            first = SimpleNamespace(input_path=first_path, scalars={"scale": 2}, snapshots={"x": "first"})
            second = SimpleNamespace(input_path=second_path, scalars={"scale": 3}, snapshots={"x": "second"})
            expected = iter((("check", first), ("check", second), ("timing", first),
                             ("check", second), ("profile", second)))

            def inspect_request(stream, metadata):
                operation, case = next(expected)
                visible = sandbox.call_args.args[-1]
                self.assertEqual(list(visible.iterdir()), [visible / _STAGED_NAME])
                self.assertTrue((visible / _STAGED_NAME).samefile(case.input_path))
                self.assertEqual(metadata["operation"], operation)
                self.assertEqual(metadata["scalars"], case.scalars)
                _write_frame(stream, metadata)

            staging_root = root / "staging"
            with (patch("justgoal_worker_cached._workload_sandbox", sandbox),
                  patch("justgoal_worker_cached.subprocess.Popen", return_value=process),
                  patch("justgoal_worker._input_parts", side_effect=lambda scalars: ({}, scalars)),
                  patch("justgoal_worker._stage_file") as old_stage,
                  patch("justgoal_worker._write_frame", side_effect=inspect_request),
                  patch.dict(sys.modules, {"safetensors.torch": safetensors})):
                with CachedWorkloadWorker(candidate, staging_root=staging_root, device="cpu",
                                          profile=("fake-ncu", 1, root)) as worker:
                    visible = sandbox.call_args.args[-1]
                    self.assertEqual(visible.parents[1], staging_root)
                    self.assertEqual(worker.check(first), (("output",), True))
                    self.assertEqual(list(visible.iterdir()), [])
                    with self.assertRaisesRegex(WorkloadCandidateError, "test failure"):
                        worker.check(second)
                    self.assertEqual(list(visible.iterdir()), [])
                    self.assertEqual(worker.timing(first, count=1), [3.0])
                    self.assertEqual(list(visible.iterdir()), [])
                    self.assertEqual(worker.check(second), (("output",), False))
                    self.assertEqual(list(visible.iterdir()), [])
                    worker.profile(second)
                    self.assertTrue(worker.profile_requested)
                    self.assertEqual(list(visible.iterdir()), [])
                    self.assertEqual(set(worker.stage_seconds), {"input_staging", "worker_check",
                                                                "worker_timing", "worker_profile"})
                old_stage.assert_not_called()
                self.assertEqual(list(staging_root.iterdir()), [])
            self.assertEqual(first_path.read_bytes(), b"first input")
            self.assertEqual(second_path.read_bytes(), b"second input")
            self.assertIsNone(next(expected, None))

    def test_cross_device_staging_fails_without_sending_a_request_or_copying(self):
        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
        sandbox = Mock(return_value=["fixture"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate.py"
            candidate.touch()
            original = root / "fixed-case.safetensors"
            original.write_bytes(b"cached")
            case = SimpleNamespace(input_path=original, scalars={}, snapshots={})
            with (patch("justgoal_worker_cached._workload_sandbox", sandbox),
                  patch("justgoal_worker_cached.subprocess.Popen", return_value=process),
                  patch("justgoal_worker_cached.os.link", side_effect=OSError(errno.EXDEV, "cross-device")),
                  patch("justgoal_worker._write_frame") as write):
                with CachedWorkloadWorker(candidate, staging_root=root, device="cpu") as worker:
                    with self.assertRaisesRegex(CandidateWorkerError, "Could not link"):
                        worker.timing(case, count=1)
                    visible = sandbox.call_args.args[-1]
                    self.assertEqual(list(visible.parent.iterdir()), [visible])
                    self.assertEqual(list(visible.iterdir()), [])
                write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
