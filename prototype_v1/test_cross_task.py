"""Provenance and final-score boundaries of cross-task learning."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from argparse import Namespace

from cross_task import check_manifest, checked_learning_input, final_summary, input_manifest, learn
from learning_store import LearningStore, verify_task_source
from shape_harness.storage import atomic_json, canonical_hash, read_json


class CrossTaskTests(unittest.TestCase):
    def setUp(self):
        base = Path(tempfile.gettempdir())
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base, prefix="cross-boundary-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def source(self, name, split="development", group="family"):
        root = self.root / name
        snapshot = {"fingerprint": name, "split": split, "task_family": group}
        atomic_json(root / "extension/snapshot.json", {**snapshot, "sha256": canonical_hash(snapshot)})
        atomic_json(root / "configuration.json", {"evidence_kind": "cpu_fixture", "planner": {"extension": {
            "split": split, "task_family": group}}})
        atomic_json(root / "execution.json", {"execution_id": name, "fingerprint": name, "ended_at": "sealed"})
        atomic_json(root / "final.json", {"status": "verified"})
        return root

    def test_frozen_split_cannot_be_relabelled(self):
        root = self.source("holdout", "holdout")
        config = read_json(root / "configuration.json")
        config["planner"]["extension"]["split"] = "development"
        atomic_json(root / "configuration.json", config)
        with self.assertRaisesRegex(ValueError, "frozen split"):
            verify_task_source(root, evidence_kind="cpu_fixture")

    def test_import_chain_cannot_launder_holdout_or_other_family(self):
        root, imported = self.source("train"), self.source("holdout", "holdout")
        atomic_json(root / "archive/submissions/import.json", {"imported_from": str(imported)})
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            verify_task_source(root, evidence_kind="cpu_fixture")
        other = self.source("other", group="other")
        atomic_json(root / "archive/submissions/import.json", {"imported_from": str(other)})
        with self.assertRaisesRegex(ValueError, "family mismatch"):
            verify_task_source(root, evidence_kind="cpu_fixture")
        valid = self.source("valid")
        atomic_json(root / "archive/submissions/import.json", {"imported_from": str(valid)})
        self.assertEqual(verify_task_source(root, evidence_kind="cpu_fixture")["split"], "development")

    def test_manifest_group_split_disjoint(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_manifest({"tasks": {"train": {"group": "same", "split": "development"},
                                       "test": {"group": "same", "split": "holdout"}}})

    def test_learning_resume_rejects_raw_or_mapping_changes(self):
        artifact = self.root / "planning/learning/view/observed.txt"
        artifact.parent.mkdir(parents=True)
        artifact.write_text("actual evidence", encoding="utf-8")
        body = {"evidence_map": {"e": {"value": "observed"}}, "files": input_manifest(self.root)}
        path = self.root / "learning-input.json"
        atomic_json(path, {**body, "sha256": canonical_hash(body)})
        self.assertEqual(checked_learning_input(path), body)
        artifact.write_text("changed evidence", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            checked_learning_input(path)
        artifact.write_text("actual evidence", encoding="utf-8")
        mutated = deepcopy(body)
        mutated["evidence_map"]["e"]["value"] = "invented"
        atomic_json(path, {**mutated, "sha256": canonical_hash(body)})
        with self.assertRaisesRegex(ValueError, "changed"):
            checked_learning_input(path)

    def test_policy_score_uses_independent_measurements(self):
        root = self.root / "run"
        atomic_json(root / "execution.json", {"execution_id": "run", "used": {
            "budget_tokens": 100, "active_seconds": 1.0, "search_gpu_seconds": 0.1}})
        atomic_json(root / "configuration.json", {"task": {"selection": {
            "metric": "weighted_geomean_speedup", "weights": {"s": 1}, "reference_us": {"s": 100}}}})
        atomic_json(root / "final.json", {"status": "verified", "selected_log_score": 999,
            "independent_verification": {"latencies_us": {"s": 20}}})
        row = final_summary(root, "same-configuration", "policy")
        self.assertAlmostEqual(row["score"], math.log(5))
        atomic_json(root / "final.json", {"status": "verification_failed", "selected_log_score": 999})
        self.assertIsNone(final_summary(root, "same-configuration", "policy")["score"])

    def test_learning_recovers_after_publication_before_final_checkpoint(self):
        from gdn import cpu_config
        from planner import configure_planner
        from planner_controller import PlannerRun
        config = cpu_config({"noncached_tokens": 4000, "active_seconds": 60, "wall_seconds": 120}, "extension")
        config["evaluator"]["global_gpu_lock"] = str(self.root / "fixture.lock")
        config["planner"] = {"mode": "p1", "proposer_count": 2, "max_workers": 1, "max_rounds": 1,
            "extension": {"allocation_mode": "dynamic", "intra_task": False, "split": "development", "task_family": "family"}}
        cfg_path = self.root / "config.json"
        atomic_json(cfg_path, config)
        configure_planner(config, self.root)
        source = self.root / "source"
        self.assertEqual(PlannerRun(config, source).run()["status"], "verified")
        manifest = self.root / "manifest.json"
        atomic_json(manifest, {"tasks": {config["task"]["id"]: {"group": "family", "split": "development"}}})
        original = LearningStore.publish
        def interrupted(store, *values, **kwargs):
            original(store, *values, **kwargs)
            raise KeyboardInterrupt("fixture crash after durable HEAD")

        for kind in ("experience", "prompt"):
            with self.subTest(kind=kind), patch("cross_task.paired_runs", side_effect=AssertionError("unexpected rerun")):
                args = Namespace(config=cfg_path, live=False, manifest=manifest, kind=kind, run_dir=self.root / kind,
                    store=self.root / "store", source=[source], source_only=True, dev_config=[], min_mean_gain=0.0,
                    max_task_regression=0.0, resume=False)
                with patch.object(LearningStore, "publish", interrupted), self.assertRaises(KeyboardInterrupt):
                    learn(args)
                state = read_json(args.run_dir / "execution.json")
                trace = args.run_dir / state["calls"][0]["record"] / "trace/protocol.jsonl"
                protocol = trace.read_bytes()
                store = LearningStore(args.store, kind)
                artifact = store.read()
                args.resume = True
                resumed = learn(args)
                self.assertEqual(resumed["status"], "published")
                self.assertEqual(resumed["used"], state["used"])
                self.assertEqual(trace.read_bytes(), protocol)
                self.assertEqual(store.head(), artifact["version"])
                self.assertEqual(len(resumed["calls"]), 1)
                self.assertEqual(artifact["provenance"]["publication_mode"], "source_only")
                self.assertIsNone(artifact["provenance"]["validation"])
                self.assertFalse((args.run_dir / "validation").exists())
                if kind == "prompt":
                    self.assertIn("diagnose duplicate routes", artifact["payload"]["policy"])


if __name__ == "__main__":
    unittest.main()
