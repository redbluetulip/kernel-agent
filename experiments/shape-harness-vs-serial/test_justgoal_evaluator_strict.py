"""Exercise full DSA and MoE feedback, timings and scratch cleanup on CPU."""

import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

if importlib.util.find_spec("torch") is not None:
    import justgoal_evaluator_strict as evaluator
else:
    with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=lambda: lambda function: function)}):
        import justgoal_evaluator_strict as evaluator


class StrictEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.selection = SimpleNamespace(
            definition={"outputs": {"output": {}}},
            shape_ids=["one", "two"],
            groups={"one": {"workload_uuids": ["a", "b"]}, "two": {"workload_uuids": ["c"]}},
            by_uuid={uuid: {"uuid": uuid} for uuid in ("a", "b", "c")},
        )
        self.ready = False
        self.calls = []
        self.temporary_cases = {}
        self.cache = Mock(identity="fixture")
        self.cache.find.side_effect = lambda row, seed, **_: self.temporary_cases.get((row["uuid"], seed))
        self.cache.build.side_effect = self.build
        self.cache.load_expected.side_effect = lambda case: case.key
        self.cache.clear_workload.side_effect = self.clear
        self.public_cache = Mock()
        self.public_cache.find.return_value = None
        self.worker = MagicMock()
        self.worker.__enter__.return_value = self.worker
        self.worker.peak_allocated_mib = 0
        self.worker.stage_seconds = {}
        self.worker.check.side_effect = lambda case: self.trace("check", case, (case.key, True))
        self.worker.timing.side_effect = lambda case, count: self.trace("timing", case, [2.0] * count)

    def build(self, row, seed, **_):
        self.assertTrue(self.ready)
        key = (row["uuid"], seed)
        case = SimpleNamespace(key=key, scratch=True)
        self.temporary_cases[key] = case
        return case

    def clear(self, uuid):
        self.temporary_cases = {k: v for k, v in self.temporary_cases.items() if k[0] != uuid}
        self.calls.append(("clear", uuid))

    def trace(self, operation, case, reply):
        self.assertTrue(self.ready, "GPU work started before permission")
        self.assertIs(self.temporary_cases.get(case.key), case)
        self.calls.append((operation, *case.key))
        return reply

    def run_evaluation(self, task, *, mode="evaluate", phase="search", wrong=None):
        args_phase = phase

        def permit(ready, granted):
            self.assertTrue(ready.is_absolute() and granted.is_absolute())
            self.assertGreater(self.cache.find.call_count, 0)
            self.cache.build.assert_not_called()
            self.ready = True

        def compare(actual, expected, outputs, task_id):
            self.assertEqual(task_id, task)
            self.assertEqual(outputs, ["output"])
            return {"all_pass": actual == expected and actual != wrong, "outputs": []}

        torch = SimpleNamespace(backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace()), cudnn=SimpleNamespace(),
        ), cuda=SimpleNamespace(max_memory_allocated=lambda: 0))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frozen = root / "reference.json"
            output = root / "result.json"
            frozen.write_text(json.dumps({task: {"a": 8, "b": 8, "c": 4}}), encoding="utf-8")
            args = ["--task", task, "--mode", mode, "--candidate", str(root / "candidate.py"),
                    "--output", str(output), "--cache-root", str(root / "cache"), "--cache-phase", phase,
                    "--max-cache-gib", "1", "--shapes", "one" if mode == "profile" else "one,two",
                    "--seeds", "0,1,2" if phase == "search" else "101,102,103",
                    "--gpu-ready", str(root / "ready"), "--gpu-permit", str(root / "permit"),
                    "--reference-file", str(frozen)]
            if mode == "profile":
                args += ["--ncu", str(root / "ncu"), "--ncu-launch-cap", "8",
                         "--ncu-report", str(root / "report")]
            with (patch.object(evaluator, "torch", torch),
                  patch.object(evaluator, "load_selection", return_value=self.selection),
                  patch.object(evaluator, "_device_identity", return_value=["fixture"]),
                  patch.object(evaluator, "CompactInputCache",
                               side_effect=lambda *args, phase, **kwargs: (
                                   self.public_cache if phase == "search" and args_phase == "final"
                                   else self.cache)),
                  patch.object(evaluator, "CompactWorkloadWorker", return_value=self.worker),
                  patch.object(evaluator, "_wait_for_gpu", side_effect=permit),
                  patch.object(evaluator, "check_outputs", side_effect=compare),
                  patch.object(evaluator, "telemetry", return_value="fixture"),
                  patch.object(evaluator, "collect_profile",
                               side_effect=lambda _, args, case: self.trace("profile", case, None)),
                  patch.object(sys, "path", list(sys.path))):
                evaluator.main(args)
            self.assertEqual(self.temporary_cases, {})
            self.cache.close.assert_called_once_with()
            return json.loads(output.read_text(encoding="utf-8"))

    def test_dsa_retains_every_workload_and_seed_zero_timing(self):
        result = self.run_evaluation("dsa_decode_fwd")
        self.assertTrue(result["all_pass"])
        self.assertAlmostEqual(result["speedup"], (4 * 2) ** 0.5)
        self.assertEqual(result["input_cache"]["scratch_cases"], 9)
        for uuid in self.selection.by_uuid:
            calls = [call for call in self.calls if call[1] == uuid]
            self.assertEqual(calls, [("check", uuid, 0), ("check", uuid, 1), ("check", uuid, 2),
                                     ("timing", uuid, 0), ("clear", uuid)])
        self.assertTrue(all(call.kwargs["count"] == 20 for call in self.worker.timing.call_args_list))
        self.assertEqual(self.cache.build.call_count, 9)

    def test_moe_final_fresh_timing_and_no_reduced_diagnostics(self):
        result = self.run_evaluation("moe_fp8_fwd", phase="final", wrong=("a", 101))
        self.assertFalse(result["all_pass"])
        self.assertNotIn("speedup", result)
        self.assertEqual(list(result["shapes"]), ["one", "two"])
        self.assertEqual(self.calls[:2], [("check", "a", 101), ("clear", "a")])
        self.assertEqual([call[2] for call in self.calls if len(call) == 3 and call[1] == "c"],
                         [101, 102, 103, 0])
        self.assertTrue(all(call.args[1] == 0 and call.kwargs == {"with_oracle": False}
                            for call in self.public_cache.find.call_args_list))

    def test_profile_keeps_all_correctness_checks_before_capturing_first_workload(self):
        result = self.run_evaluation("dsa_decode_fwd", mode="profile")
        self.assertEqual(result["profile_workload_uuid"], "a")
        self.assertEqual([call for call in self.calls if call[0] == "check"],
                         [("check", uuid, seed) for uuid in ("a", "b") for seed in (0, 1, 2)])
        self.assertEqual(self.calls[-2:], [("profile", "a", 0), ("clear", "a")])

    def test_final_can_open_only_public_timing_input_from_search_cache(self):
        public = SimpleNamespace(scratch=False)
        row = {"uuid": "a"}
        search = Mock()
        search.find.return_value = public
        self.cache.find.reset_mock()
        inputs = evaluator.StrictInputs(self.cache, {"one": ["a"]}, [101, 102, 103], "evaluate",
                                        {"a": row}, public_timing_cache=search)
        self.assertIs(inputs.get("a", 0), public)
        search.find.assert_called_once_with(row, 0, with_oracle=False)
        self.assertEqual([call.args[1] for call in self.cache.find.call_args_list], [101, 102, 103])

    @unittest.skipUnless(os.name == "posix", "HISTORICAL_WSL scratch uses flock")
    def test_reap_cleans_abandoned_scratch_and_keeps_waiting_evaluations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            stale = root / ".strict-eval-abandoned"
            stale.mkdir()
            (stale / ".lease").touch()
            (stale / "previous-input").touch()
            unrelated = root / "fixture"
            unrelated.mkdir()
            with evaluator._scratch_directory(root) as current, evaluator._scratch_directory(root) as waiting:
                evaluator._reap_scratch(current)
                self.assertTrue(current.is_dir())
                self.assertTrue(waiting.is_dir())
                self.assertFalse(stale.exists())
                self.assertTrue(unrelated.is_dir())


if __name__ == "__main__":
    unittest.main()
