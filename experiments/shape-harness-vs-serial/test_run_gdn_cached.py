"""CPU tests for durable search-receipt reuse and the read-only batch entry point."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_gdn_cached as runner
from shape_harness.storage import atomic_json, canonical_hash, read_json, snapshot


class ReusingEvaluatorTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name).resolve()
        self.root = base / "run"
        self.lock = base / "gpu.lock"
        self.config = {"evaluator": {"command": ["fixture"], "global_gpu_lock": str(self.lock),
                                    "reuse_successful_search": True},
                       "task": {"id": "gdn_fwd", "shape_ids": ["s0", "s1"]}}
        self.source = base / "candidate"
        self.source.mkdir()
        self.source_file = self.source / "candidate.py"
        self.source_file.write_text("def run(): return 1\n", encoding="utf-8")
        self.original, manifest = self.make_evaluation("e000001")
        self.digest = manifest["sha256"]
        self.values = {"s0": 1.0, "s1": 2.0}
        raw = {"task": "gdn_fwd", "mode": "evaluate", "all_pass": True,
               "shapes": {shape: {"all_pass": True, "candidate": {"median_us": value}}
                          for shape, value in self.values.items()}}
        self.original_outcome = {"status": "ok", "all_pass": True, "returncode": 0, "raw_result": raw,
                                 "latencies_us": self.values, "source_sha256": self.digest,
                                 "gpu_seconds": 120.0, "queue_seconds": 90.0}
        atomic_json(self.original / "outcome.json", self.original_outcome)
        candidate_id = f"c-{self.digest}"
        self.state = {"config_sha256": canonical_hash(self.config),
                      "candidates": [{"id": candidate_id, "evaluation_id": "e000001",
                                      "source_sha256": self.digest, "latencies_us": self.values}],
                      "evaluations": [{"id": "e000001", "record": "evaluations/e000001", "phase": "search",
                                       "status": "ok", "all_pass": True, "duplicate_source": False,
                                       "source_sha256": self.digest, "candidate_id": candidate_id,
                                       "latencies_us": self.values}]}
        atomic_json(self.root / "state.json", self.state)

    def make_evaluation(self, ident):
        record = self.root / "evaluations" / ident
        manifest = snapshot(self.source, record / "source")
        atomic_json(record / "source-manifest.json", manifest)
        return record, manifest

    def test_reuse_links_to_the_original_without_launching_an_evaluator(self):
        record, manifest = self.make_evaluation("e000002")
        evaluator = runner.ReusingCommandEvaluator(self.config, self.root)
        with patch.object(runner.CommandEvaluator, "evaluate") as fresh:
            outcome = evaluator.evaluate(record / "source", record)
        fresh.assert_not_called()
        self.assertEqual(outcome["latencies_us"], self.values)
        self.assertEqual(outcome["raw_result"], self.original_outcome["raw_result"])
        self.assertEqual(outcome["queue_seconds"], 0.0)
        self.assertEqual(outcome["gpu_seconds"], 0.0)
        self.assertEqual(outcome["receipt_reuse"], {
            "evaluation_id": "e000001", "outcome": "evaluations/e000001/outcome.json",
            "outcome_sha256": hashlib.sha256((self.original / "outcome.json").read_bytes()).hexdigest(),
            "source_manifest_sha256": canonical_hash(manifest),
        })
        self.assertEqual(read_json(record / "normalized.json"), outcome)
        self.assertFalse((record / "evaluation.json").exists())
        self.assertFalse(self.lock.exists())

    def test_final_and_disabled_reuse_always_dispatch_a_fresh_evaluation(self):
        record, _ = self.make_evaluation("e000002")
        evaluator = runner.ReusingCommandEvaluator(self.config, self.root)
        with patch.object(runner.CommandEvaluator, "evaluate", return_value={"fresh": True}) as fresh:
            self.assertEqual(evaluator.evaluate(record / "source", record, phase="final"), {"fresh": True})
            fresh.assert_called_once_with(record / "source", record, phase="final")

        self.config["evaluator"]["reuse_successful_search"] = False
        self.state["config_sha256"] = canonical_hash(self.config)
        atomic_json(self.root / "state.json", self.state)
        evaluator = runner.ReusingCommandEvaluator(self.config, self.root)
        with patch.object(runner.CommandEvaluator, "evaluate", return_value={"fresh": True}) as fresh:
            self.assertEqual(evaluator.evaluate(record / "source", record), {"fresh": True})
            fresh.assert_called_once_with(record / "source", record, phase="search")

    def test_receipt_requires_the_exact_source_original_index_and_valid_outcome(self):
        record, manifest = self.make_evaluation("e000002")
        evaluator = runner.ReusingCommandEvaluator(self.config, self.root)
        ledger = self.state["evaluations"][0]
        for field, value in (("phase", "final"), ("duplicate_source", True), ("all_pass", False),
                             ("record", "../different-run/evaluations/e000001"), ("latencies_us", {"s0": 1.0})):
            with self.subTest(field=field):
                atomic_json(self.root / "state.json", {**self.state, "evaluations": [{**ledger, field: value}]})
                with patch.object(runner.CommandEvaluator, "evaluate", return_value={"fresh": True}) as fresh:
                    self.assertEqual(evaluator.evaluate(record / "source", record), {"fresh": True})
                    fresh.assert_called_once()
        atomic_json(self.root / "state.json", self.state)

        with patch.object(runner.CommandEvaluator, "evaluate", return_value={"fresh": True}) as fresh:
            atomic_json(record / "source-manifest.json", {**manifest, "files": {"candidate.py": "different"}})
            self.assertEqual(evaluator.evaluate(record / "source", record), {"fresh": True})
            atomic_json(record / "source-manifest.json", manifest)
            atomic_json(self.original / "outcome.json", {**self.original_outcome, "status": "timeout"})
            self.assertEqual(evaluator.evaluate(record / "source", record), {"fresh": True})
            self.assertEqual(fresh.call_count, 2)


class CachedBatchCommandTest(unittest.TestCase):
    def test_agent_feedback_identifies_only_successful_receipt_reuse(self):
        controller = runner.CachedRunController({"limits": {}, "search": {}}, Path("run"), None, None)
        result = {"receipt_reuse": {"evaluation_id": "e000001"}}
        successful = {"status": "ok", "all_pass": True}
        timed_out = {"status": "timeout", "all_pass": False}
        with patch.object(runner.Controller, "_finish_evaluation", side_effect=[successful, timed_out, successful]):
            self.assertEqual(controller._finish_evaluation({}, result),
                             {**successful, "reused_evaluation_id": "e000001"})
            self.assertEqual(controller._finish_evaluation({}, result), timed_out)
            self.assertEqual(controller._finish_evaluation({}, {}), successful)
        self.assertNotIn("reused_evaluation_id", successful)

    def test_batch_defaults_to_plan_and_explicit_execution_uses_factory(self):
        manifest = Path("manifest.json")
        plan = {"execute": False, "jobs": [{"id": "fixture", "_config": {"evaluator": {"reuse_successful_search": True}}}]}
        with (patch.object(runner, "build_plan", return_value=plan), patch.object(runner, "_validate_cached_config"),
              patch.object(runner, "execute_batch", return_value={"status": "complete"}) as execute,
              redirect_stdout(io.StringIO()) as rendered):
            self.assertEqual(runner.main(["batch", str(manifest)]), 0)
            execute.assert_not_called()
            self.assertTrue(json.loads(rendered.getvalue())["jobs"][0]["reuse_successful_search"])
            self.assertEqual(runner.main(["batch", str(manifest), "--execute", "--resume"]), 0)
            execute.assert_called_once_with(manifest, resume=True, command_factory=runner._job_command)


if __name__ == "__main__":
    unittest.main()
