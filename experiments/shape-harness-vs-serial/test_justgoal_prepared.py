"""CPU contract tests for evaluator preparation and per-workload input reuse."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import justgoal_worker_prepared as prepared_worker
from candidate_worker import _write_frame


if importlib.util.find_spec("torch") is not None:
    import justgoal_evaluator_prepared as evaluator
else:
    with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=lambda: lambda function: function)}):
        import justgoal_evaluator_prepared as evaluator


class PreparedEvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.selection = SimpleNamespace(
            task_id="gdn_fwd",
            definition={"outputs": {"output": {}}},
            shape_ids=["s1", "s2"],
            groups={"s1": {"workload_uuids": ["a", "b"]}, "s2": {"workload_uuids": ["c"]}},
        )

    def test_replay_stages_seed_zero_once_and_hides_it_from_the_next_check(self):
        def split(inputs):
            return {name: value for name, value in inputs.items() if name == "tensor"}, {
                name: value for name, value in inputs.items() if name != "tensor"
            }

        def stage(path, tensors):
            path.write_text(tensors["tensor"], encoding="utf-8")
            return tensors

        reply = io.BytesIO()
        for value in ("seed-0", "seed-1"):
            _write_frame(reply, {"status": "ok", "peak_allocated_mib": 0,
                                 "input_snapshots": {"tensor": value}, "output_count": 1})
        _write_frame(reply, {"status": "ok", "peak_allocated_mib": 0, "samples_us": [7.0]})
        reply.seek(0)
        process = Mock(stdin=io.BytesIO(), stdout=reply)
        safetensors = SimpleNamespace(load=lambda _: {"output.0": "output"})
        sandbox = Mock(return_value=["fixture"])
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            candidate = Path(directory) / "candidate.py"
            candidate.touch()
            with (patch.object(prepared_worker, "_workload_sandbox", sandbox),
                  patch.object(prepared_worker.subprocess, "Popen", return_value=process),
                  patch.object(prepared_worker, "TemporaryDirectory",
                               side_effect=lambda **kwargs: TemporaryDirectory(dir=directory, **kwargs)),
                  patch.object(prepared_worker, "_input_parts", side_effect=split),
                  patch("justgoal_worker._input_parts", side_effect=split),
                  patch.object(prepared_worker, "_stage_file", side_effect=stage) as staging,
                  patch.dict(sys.modules, {"safetensors.torch": safetensors})):
                with prepared_worker.PreparedWorkloadWorker(candidate, device="cpu") as worker:
                    mounted = sandbox.call_args.args[-1]
                    self.assertEqual(worker.check({"tensor": "seed-0", "scale": 2}, retain_for_timing=True),
                                     (("output",), True))
                    self.assertEqual(list(mounted.iterdir()), [])
                    self.assertEqual(worker.check({"tensor": "seed-1", "scale": 3}), (("output",), True))
                    self.assertEqual((mounted / worker._input_file.name).read_text(), "seed-1")
                    self.assertEqual(worker.timing(None, count=1), [7.0])
                    self.assertEqual((mounted / worker._input_file.name).read_text(), "seed-0")
                    self.assertEqual(staging.call_count, 2)

    def test_evaluate_and_check_keep_the_expected_seeds_and_timings(self):
        worker = Mock(spec=prepared_worker.PreparedWorkloadWorker)
        worker.check.return_value = (("output",), True)
        worker.timing.return_value = [2.0] * evaluator.TIMING_SAMPLES
        oracle = Mock()
        row = {"uuid": "a"}
        for mode, seeds, expected_calls in (("check", [0], [0]), ("evaluate", [0, 1, 2], [0, 1, 2]),
                                            ("evaluate", [101, 102, 103], [101, 102, 103, 0])):
            with self.subTest(mode=mode, seeds=seeds):
                worker.reset_mock()
                oracle.reset_mock()
                with (patch.object(evaluator, "load_inputs", side_effect=lambda _selection, _row, seed: seed) as load,
                      patch.object(evaluator, "check_outputs", side_effect=lambda *_: {"all_pass": True})):
                    result = evaluator._evaluate_workload(self.selection, row, seeds, worker, oracle, 12.0,
                                                          mode, defaultdict(float))
                self.assertTrue(result["all_pass"])
                self.assertEqual([call.args[-1] for call in load.call_args_list], expected_calls)
                self.assertEqual([check["seed"] for check in result["checks"]], seeds)
                if mode == "check":
                    worker.timing.assert_not_called()
                    self.assertNotIn("candidate", result)
                else:
                    worker.timing.assert_called_once_with(None if 0 in seeds else 0, count=evaluator.TIMING_SAMPLES)
                    self.assertEqual(result["speedup"], 6)
                    if 101 in seeds:
                        self.assertEqual(oracle.expected.call_args_list[0].args, ("a", 0, 101))
                worker.discard_timing_input.assert_called_once_with()

    def test_check_scope_matches_assigned_shape_and_only_seed_zero(self):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(mode="check", shapes="s1", seeds="0", ncu=None, ncu_report=None,
                                  ncu_launch_cap=None, workload=None)
        self.assertEqual(evaluator._assigned_cases(parser, args, self.selection), ({"s1": ["a", "b"]}, [0]))
        args.workload = "b"
        self.assertEqual(evaluator._assigned_cases(parser, args, self.selection), ({"s1": ["b"]}, [0]))
        for name, value in (("workload", "c"), ("seeds", "0,1"), ("shapes", "s1,s2"), ("mode", "evaluate")):
            unexpected = argparse.Namespace(**{**vars(args), name: value})
            with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                evaluator._assigned_cases(parser, unexpected, self.selection)

    def test_diagnostic_hashes_only_its_selected_capture(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            paths = {key: Path(directory) / key for key in ("a", "b")}
            paths["a"].write_bytes(b"capture")
            paths["b"].write_bytes(b"tampered")
            expected = hashlib.sha256(b"capture").hexdigest()
            self.selection.by_uuid = {
                key: {"inputs": {"tensor": {"type": "safetensors", "path": "./" + str(key)}}}
                for key in paths
            }
            self.selection.assets = paths
            self.selection.provenance = {"captured_tensors": {key: {"sha256": expected} for key in paths}}
            evaluator._verify_check_inputs(self.selection, {"s1": ["a"]})
            with self.assertRaisesRegex(ValueError, "Captured JustGoal tensor file changed"):
                evaluator._verify_check_inputs(self.selection, {"s1": ["a", "b"]})

    def test_handshake_waits_after_signalling_ready(self):
        with TemporaryDirectory() as directory:
            ready = Path(directory) / "ready"
            permit = ready.with_name("permit")

            def confirm_and_grant(_):
                self.assertTrue(ready.is_file())
                self.assertFalse(permit.exists())
                permit.touch()

            with patch.object(evaluator.time, "sleep", side_effect=confirm_and_grant) as wait:
                evaluator._wait_for_gpu(ready, permit)
            wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
