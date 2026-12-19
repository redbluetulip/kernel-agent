"""Exercise cached scoring, diagnostic scope and GPU permit ordering on CPU."""

import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

if importlib.util.find_spec("torch") is not None:
    import justgoal_evaluator_cached as evaluator
else:
    with patch.dict(sys.modules, {"torch": SimpleNamespace(no_grad=lambda: lambda function: function)}):
        import justgoal_evaluator_cached as evaluator


class CachedEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.selection = SimpleNamespace(
            definition={"outputs": {"output": {}}},
            shape_ids=["one", "two"],
            groups={"one": {"workload_uuids": ["a", "b"]}, "two": {"workload_uuids": ["c"]}},
            by_uuid={uuid: {"uuid": uuid} for uuid in ("a", "b", "c")},
        )
        self.permit = False
        self.calls = []
        self.cache = Mock(identity="fixture")
        self.cache.find.side_effect = lambda row, seed, **_: (row["uuid"], seed)
        self.cache.load_expected.side_effect = lambda case: case
        self.worker = MagicMock()
        self.worker.__enter__.return_value = self.worker
        self.worker.peak_allocated_mib = 0
        self.worker.stage_seconds = {}
        self.worker.check.side_effect = lambda case: self.trace("check", case, (case, True))
        self.worker.timing.side_effect = lambda case, count: self.trace("timing", case, [2.0] * count)

    def trace(self, operation, case, reply):
        self.assertTrue(self.permit, "GPU work started before permission")
        self.calls.append((operation, *case))
        return reply

    def run_evaluation(self, *, mode="evaluate", phase="search", full_diagnostics=False, wrong=None):
        def permit(ready, granted):
            self.assertTrue(ready.is_absolute() and granted.is_absolute())
            self.assertGreater(self.cache.find.call_count, 0)
            self.permit = True

        def compare(actual, expected, *_):
            return {"all_pass": actual == expected and actual != wrong, "outputs": []}

        torch = SimpleNamespace(backends=SimpleNamespace(
            cuda=SimpleNamespace(matmul=SimpleNamespace()), cudnn=SimpleNamespace(),
        ), cuda=SimpleNamespace(max_memory_allocated=lambda: 0))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frozen = root / "reference.json"
            output = root / "result.json"
            frozen.write_text(json.dumps({"gdn_fwd": {"a": 8, "b": 8, "c": 4}}), encoding="utf-8")
            args = ["--task", "gdn_fwd", "--mode", mode, "--candidate", str(root / "candidate.py"),
                    "--output", str(output), "--cache-root", str(root / "cache"), "--cache-phase", phase,
                    "--shapes", "one" if mode == "profile" else "one,two",
                    "--seeds", "0,1,2" if phase == "search" else "101,102,103",
                    "--gpu-ready", str(root / "ready"), "--gpu-permit", str(root / "permit"),
                    "--reference-file", str(frozen)]
            if mode == "profile":
                args += ["--ncu", str(root / "ncu"), "--ncu-launch-cap", "8",
                         "--ncu-report", str(root / "report")]
            if full_diagnostics:
                args.append("--full-diagnostics")
            with (patch.object(evaluator, "torch", torch),
                  patch.object(evaluator, "load_selection", return_value=self.selection),
                  patch.object(evaluator, "_device_identity", return_value=["fixture"]),
                  patch.object(evaluator, "InputCache", return_value=self.cache),
                  patch.object(evaluator, "CachedWorkloadWorker", return_value=self.worker),
                  patch.object(evaluator, "_wait_for_gpu", side_effect=permit),
                  patch.object(evaluator, "check_outputs", side_effect=compare),
                  patch.object(evaluator, "telemetry", return_value="fixture"),
                  patch.object(evaluator, "collect_profile",
                               side_effect=lambda _, args, case: self.trace("profile", case, None)),
                  patch.object(sys, "path", list(sys.path))):
                evaluator.main(args)
            return json.loads(output.read_text(encoding="utf-8"))

    def test_pass_covers_every_workload_seed_and_score(self):
        result = self.run_evaluation()
        self.assertTrue(result["all_pass"])
        self.assertAlmostEqual(result["speedup"], (4 * 2) ** 0.5)
        self.assertEqual(result["input_cache"]["first_use_hits"], 9)
        self.cache.build.assert_not_called()
        for uuid in self.selection.by_uuid:
            workload_calls = [call for call in self.calls if call[1] == uuid]
            self.assertEqual(workload_calls, [("check", uuid, 0), ("check", uuid, 1), ("check", uuid, 2),
                                              ("timing", uuid, 0)])
        self.assertTrue(all(call.kwargs["count"] == 20 for call in self.worker.timing.call_args_list))

    def test_first_search_failure_never_scores_or_executes_later_cases(self):
        result = self.run_evaluation(wrong=("a", 1))
        self.assertFalse(result["all_pass"])
        self.assertNotIn("speedup", result)
        self.assertEqual(result["stopped_after_failure"]["workload_uuid"], "a")
        self.assertEqual(self.calls, [("check", "a", 0), ("check", "a", 1)])
        self.assertEqual(list(result["shapes"]), ["one"])

    def test_full_diagnostics_and_final_continue_after_a_failure(self):
        for phase, full, seeds in (("search", True, [0, 1, 2]), ("final", False, [101, 102, 103])):
            with self.subTest(phase=phase):
                self.calls.clear()
                result = self.run_evaluation(phase=phase, full_diagnostics=full, wrong=("a", seeds[0]))
                self.assertFalse(result["all_pass"])
                self.assertNotIn("stopped_after_failure", result)
                self.assertEqual(list(result["shapes"]), ["one", "two"])
                self.assertEqual([call[2] for call in self.calls if call[1] == "c"], [*seeds, 0])

    def test_cold_cache_build_follows_permission(self):
        self.cache.find.return_value = None
        self.cache.find.side_effect = None
        self.cache.build.side_effect = lambda row, seed, **_: self.trace(
            "build", (row["uuid"], seed), (row["uuid"], seed),
        )
        result = self.run_evaluation()
        self.assertEqual(result["input_cache"]["built"], 9)
        self.assertEqual(self.calls[:2], [("build", "a", 0), ("check", "a", 0)])

    def test_profile_probes_only_captured_uuid_and_seed(self):
        result = self.run_evaluation(mode="profile")
        self.assertEqual(self.calls, [("check", "a", 0), ("profile", "a", 0)])
        self.assertEqual(result["profile_workload_uuid"], "a")


if __name__ == "__main__":
    unittest.main()
