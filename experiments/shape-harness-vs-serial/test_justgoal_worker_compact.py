"""CPU contract tests for the compact workload worker and ordered input copies."""

from contextlib import contextmanager
import errno
import hashlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from candidate_worker import CandidateWorkerError, _write_frame
from justgoal_worker import WorkloadCandidateError, _WorkloadInputError
import justgoal_worker_compact as compact


class CompactStagingTest(unittest.TestCase):
    def test_sandbox_reuses_original_bind_mounts_and_switches_only_child_entrypoint(self):
        visible = Path("visible")
        with patch("justgoal_worker._sandbox", return_value=["bwrap", "--", "python", "/candidate_worker.py"]):
            argv = compact._compact_sandbox(Path("candidate.py"), "cpu", None, visible)
        boundary = argv.index("--")
        self.assertEqual(argv[boundary + 1:], ["python", "/justgoal_worker_compact.py"])
        self.assertEqual(argv[1:boundary], [
            "--ro-bind", str(Path(compact.justgoal_worker.__file__).resolve()), "/justgoal_worker.py",
            "--ro-bind", str(visible), str(compact._SANDBOX_INPUTS.parent),
            "--ro-bind", str(Path(compact.__file__).resolve()), "/justgoal_worker_compact.py",
        ])

    def test_linked_workload_files_are_visible_only_during_their_request(self):
        response = io.BytesIO()
        _write_frame(response, {"status": "ok", "peak_allocated_mib": 0, "output_count": 1,
                                "input_snapshots": {"x": "before"}})
        _write_frame(response, {"status": "error", "kind": "candidate_error", "error": "fixture failure"})
        _write_frame(response, {"status": "ok", "peak_allocated_mib": 0, "samples_us": [7.0]})
        response.seek(0)
        process = Mock(stdin=io.BytesIO(), stdout=response)
        sandbox = Mock(return_value=["fixture"])
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source, base, overlay = (root / name for name in ("candidate.py", "base", "overlay"))
            for index, path in enumerate((source, base, overlay)):
                path.write_bytes(bytes([index]))
            pair = SimpleNamespace(input_paths=(base, overlay), scalars={"scale": 2}, snapshots={"x": "before"})
            full = SimpleNamespace(input_paths=(base,), scalars={"scale": 3}, snapshots={"x": "before"})
            expected = iter((("check", pair), ("check", full), ("timing", full)))

            def inspect_request(stream, metadata):
                op, case = next(expected)
                self.assertEqual(metadata["operation"], op)
                self.assertEqual(metadata["scalars"], case.scalars)
                self.assertEqual(metadata["input_count"], len(case.input_paths))
                visible = sandbox.call_args.args[-1]
                names = compact._INPUT_NAMES[:len(case.input_paths)]
                self.assertEqual({file.name for file in visible.iterdir()}, set(names))
                for file, original in zip(names, case.input_paths):
                    self.assertTrue((visible / file).samefile(original))
                _write_frame(stream, metadata)

            with (patch.object(compact, "_compact_sandbox", sandbox),
                  patch.object(compact.subprocess, "Popen", return_value=process),
                  patch("justgoal_worker._input_parts", side_effect=lambda values: ({}, values)),
                  patch("justgoal_worker._stage_file") as original_stage,
                  patch("justgoal_worker._write_frame", side_effect=inspect_request),
                  patch.dict(sys.modules, {"safetensors.torch": SimpleNamespace(load=lambda _: {"output.0": 1})})):
                with compact.CompactWorkloadWorker(source, staging_root=root, device="cpu") as worker:
                    self.assertEqual(worker.check(pair), ((1,), True))
                    self.assertEqual(list(worker.visible.iterdir()), [])
                    with self.assertRaisesRegex(WorkloadCandidateError, "fixture failure"):
                        worker.check(full)
                    self.assertEqual(list(worker.visible.iterdir()), [])
                    self.assertEqual(worker.timing(full, count=1), [7.0])
                    self.assertEqual(list(worker.visible.iterdir()), [])
                original_stage.assert_not_called()

    def test_failure_linking_the_second_file_leaves_neither_file_visible(self):
        link = os.link
        sandbox = Mock(return_value=["fixture"])
        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidate, first, second = (root / name for name in ("candidate.py", "first", "second"))
            for path in (candidate, first, second):
                path.touch()

            def fail_second(source, target, **kwargs):
                if source == second:
                    raise OSError(errno.EXDEV, "cross-device")
                return link(source, target, **kwargs)

            case = SimpleNamespace(input_paths=(first, second), scalars={}, snapshots={})
            with (patch.object(compact, "_compact_sandbox", sandbox),
                  patch.object(compact.subprocess, "Popen", return_value=process),
                  patch.object(compact.os, "link", side_effect=fail_second),
                  patch("justgoal_worker._write_frame") as request):
                with compact.CompactWorkloadWorker(candidate, staging_root=root, device="cpu") as worker:
                    with self.assertRaisesRegex(CandidateWorkerError, "Could not link"):
                        worker.timing(case)
                    self.assertEqual(list(worker.visible.parent.iterdir()), [worker.visible])
                    self.assertEqual(list(worker.visible.iterdir()), [])
                request.assert_not_called()


class CompactRequestTest(unittest.TestCase):
    def test_split_input_copies_in_global_tensor_name_order_and_uses_fresh_storage(self):
        positions = {"inputs.safetensors": ["z", "a"], "inputs-overlay.safetensors": ["m", "b"]}
        calls = []

        def copy(name, **kwargs):
            calls.append((name, kwargs))
            return object()

        @contextmanager
        def open_tensors(path, **kwargs):
            self.assertEqual(kwargs, {"framework": "pt", "device": "cpu"})
            yield SimpleNamespace(keys=lambda: positions[path.name],
                                  get_tensor=lambda name: SimpleNamespace(to=lambda **kw: copy(name, **kw)))

        package = SimpleNamespace(safe_open=open_tensors, SafetensorError=ValueError)
        with patch.dict(sys.modules, {"safetensors": package}):
            first = compact._load_compact_inputs(2, "cuda")
            second = compact._load_compact_inputs(2, "cuda")
            self.assertEqual(list(first), ["a", "b", "m", "z"])
            self.assertEqual(calls, [(name, {"device": "cuda", "copy": True}) for name in first] * 2)
            self.assertTrue(all(first[name] is not second[name] for name in first))
            self.assertEqual(list(compact._load_compact_inputs(1, "cpu")), ["a", "z"])
            positions["inputs-overlay.safetensors"].append("a")
            with self.assertRaisesRegex(_WorkloadInputError, "Duplicate tensor"):
                compact._load_compact_inputs(2, "cuda")

    def test_check_snapshots_actual_tensor_bytes_after_the_candidate_runs(self):
        class Tensor:
            shape = (1,)
            dtype = "torch.uint8"

            def __init__(self, value):
                self.value = value

            def detach(self):
                return self

            def to(self, device):
                if device != "cpu":
                    raise AssertionError(f"Expected CPU snapshot, received {device}")
                return self

        tensor = Tensor(b"before")

        def candidate(**inputs):
            inputs["x"].value = b"modified"
            return "output"

        torch = SimpleNamespace(Tensor=Tensor)
        request = {"input_count": 2, "operation": "check", "scalars": {"scale": 1}}
        with (patch.dict(sys.modules, {"torch": torch, "safetensors.torch": SimpleNamespace(save=lambda _: b"output")}),
              patch.object(compact, "_load_compact_inputs", return_value={"x": tensor}),
              patch.object(compact, "_byte_view", side_effect=lambda value: memoryview(value.value)),
              patch.object(compact, "_capture_outputs", return_value=(1, {}))):
            metadata, payload = compact._request_compact_case(request, candidate, "cpu")
        self.assertEqual(payload, b"output")
        self.assertEqual(metadata["output_count"], 1)
        self.assertEqual(metadata["input_snapshots"], {
            "x": {"shape": [1], "dtype": "torch.uint8", "sha256": hashlib.sha256(b"modified").hexdigest()},
        })

    def test_timing_delegates_to_the_same_cuda_sampler_and_profile_keeps_warmup_order(self):
        history = []
        cudart = SimpleNamespace(cudaProfilerStart=lambda: history.append("start"),
                                 cudaProfilerStop=lambda: history.append("stop"))
        torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: history.append("sync"), cudart=lambda: cudart))

        def candidate(**kwargs):
            self.assertEqual(kwargs, {"tensor": "fresh", "scale": 2})
            history.append("call")

        request = {"input_count": 2, "scalars": {"scale": 2}}
        with (patch.dict(sys.modules, {"torch": torch, "safetensors.torch": SimpleNamespace(save=None)}),
              patch.object(compact, "_load_compact_inputs", side_effect=lambda *_: {"tensor": "fresh"}) as load,
              patch.object(compact, "_measure_candidate", return_value=[2.0] * 20) as sample):
            self.assertEqual(compact._request_compact_case({**request, "operation": "timing", "count": 20},
                                                           candidate, "cuda"), ({"samples_us": [2.0] * 20}, b""))
            sample.assert_called_once_with(candidate, {"tensor": "fresh", "scale": 2}, 20, torch)
            self.assertEqual(compact._request_compact_case({**request, "operation": "profile"}, candidate, "cuda"), ({}, b""))
            self.assertEqual(history, ["call", "call", "call", "sync", "start", "call", "sync", "stop"])
            self.assertEqual([call.args for call in load.call_args_list], [(2, "cuda"), (2, "cuda")])


if __name__ == "__main__":
    unittest.main()
