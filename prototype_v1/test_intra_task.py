"""Evidence isolation and revision semantics for the task-local Analyzer."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment-tools"))
from archive_store import Archive
from intra_task import apply_delta, build_evidence_view, new_knowledge, validate_delta
from shape_harness.storage import atomic_json, read_json


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.knowledge = new_knowledge("task", "run", {"prior": "input"})
        self.evidence = {"schema": 1, "task_id": "task", "run_id": "run", "round_id": "r1",
                         "snapshot_id": "snapshot1", "evidence_ids": ["s-visible", "worker:w1"]}
        self.change = {"action": "create", "id": "precision", "expected_revision": 0,
                       "statement": "Output precision may be reusable from a failing version.",
                       "status": "hypothesis", "scope": "Only the tested workload; cause unproven.",
                       "evidence_ids": ["s-visible"], "next_test": "Keep output edit; revert inverse precision."}

    def delta(self, change=None, version=0):
        return {"base_version": version, "changes": [deepcopy(change or self.change)], "reason": "New evidence."}

    def test_revision_with_counterevidence_and_retirement_preserves_old_snapshots(self):
        first = apply_delta(self.knowledge, self.delta(), self.evidence)
        self.assertEqual(self.knowledge["entries"], {})
        self.assertEqual(first["entries"]["precision"]["revision"], 1)
        update = {**self.change, "action": "update", "expected_revision": 1, "status": "needs_review",
                  "statement": "A later failure contradicts the current scope."}
        second = apply_delta(first, self.delta(update, 1), self.evidence)
        self.assertEqual(first["entries"]["precision"]["status"], "hypothesis")
        retire = {**update, "action": "retire", "expected_revision": 2, "status": "refuted", "next_test": ""}
        third = apply_delta(second, self.delta(retire, 2), self.evidence)
        self.assertEqual(third["version"], 3)
        self.assertFalse(third["entries"]["precision"]["active"])
        self.assertEqual(third["entries"]["precision"]["revision"], 3)
        self.assertEqual(third["last_snapshot_id"], self.evidence["snapshot_id"])

    def test_no_change_and_seed_are_not_aliased(self):
        original = {"notes": ["a"]}
        knowledge = new_knowledge("task", "run", original)
        original["notes"].append("b")
        self.assertEqual(knowledge["seed"], {"notes": ["a"]})
        result = apply_delta(knowledge, {"base_version": 0, "changes": [], "reason": "Nothing new."}, self.evidence)
        self.assertEqual(result, knowledge)
        result["seed"]["notes"].append("c")
        self.assertNotEqual(result, knowledge)

    def test_invalid_outputs_do_not_mutate_state(self):
        mutations = [
            {"base_version": True}, {"base_version": 1}, {"reason": ""}, {"extra": "bad"},
            {"changes": [self.change, self.change]},
        ]
        for patch in mutations:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_delta({**self.delta(), **patch}, self.knowledge, self.evidence)
        for field, value in (("id", "../escape"), ("action", "remove"), ("status", "proven"),
                             ("expected_revision", True), ("expected_revision", 1),
                             ("statement", "x" * 8001), ("evidence_ids", ["s-future"]),
                             ("evidence_ids", []), ("evidence_ids", ["s-visible", "s-visible"])):
            with self.subTest(field=field, value=str(value)[:40]), self.assertRaises(ValueError):
                validate_delta(self.delta({**self.change, field: value}), self.knowledge, self.evidence)
        self.assertEqual(self.knowledge["version"], 0)
        self.assertEqual(self.knowledge["entries"], {})

    def test_cross_task_and_stale_revisions_rejected(self):
        for key in ("task_id", "run_id"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_delta(self.delta(), self.knowledge, {**self.evidence, key: "other"})
        first = apply_delta(self.knowledge, self.delta(), self.evidence)
        for action in ("create", "update", "retire"):
            with self.subTest(action=action), self.assertRaises(ValueError):
                apply_delta(first, self.delta({**self.change, "action": action}, 1), self.evidence)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="proto-intra-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = Archive(self.root / "run")
        atomic_json(self.archive.run / "execution.json", {"execution_id": "run", "task_id": "task"})
        source = self.root / "source"
        source.mkdir()
        (source / "candidate.py").write_text("def kernel(): return 1\n", encoding="utf-8")
        self.candidate, _ = self.archive.capture(source)
        self.sid = "s-" + "1" * 32
        self.eid = "e-" + "2" * 32
        self.archive.save({"submission_id": self.sid, "candidate_id": self.candidate,
                           "evaluation_id": self.eid, "execution_id": "worker-run", "phase": "search",
                           "status": "passed", "scope": {"shapes": ["a"]}, "qualified": True})
        self.worker = {"task_id": "r000001-t001", "round_id": "r000001", "record": "workers/w1",
                       "execution_id": "worker-run", "status": "completed", "submission_ids": [self.sid]}
        self.branch = self.archive.run / "workers/w1"
        atomic_json(self.branch / "execution.json", {"execution_id": "worker-run", "task_id": "task",
                    "ended_at": "2026-12-09", "status": "episode_complete",
                    "assignment": {"run_id": "run", "round_id": "r000001", "task_id": "r000001-t001"}})
        (self.branch / "trace").mkdir()
        (self.branch / "trace/protocol.jsonl").write_text('{"message":"actual edit and observation"}\n', encoding="utf-8")
        (self.branch / "prompt.txt").write_text("actual worker instruction", encoding="utf-8")
        (self.branch / "search-events.jsonl").write_text('{"phase":"search"}\n', encoding="utf-8")
        (self.branch / "observations").mkdir()
        (self.branch / "observations/worker-notes.md").write_text("A failing attempt retained one useful edit.", encoding="utf-8")
        (self.branch / "final.json").write_text('{"secret":"final"}', encoding="utf-8")
        (self.branch / ".oracle-cache").mkdir()
        (self.branch / ".oracle-cache/reference.txt").write_text("hidden reference", encoding="utf-8")

    def build(self, destination=None, workers=None, **identity):
        return build_evidence_view(self.archive, [self.worker] if workers is None else workers,
                                   destination or self.root / "view",
                                   **({"task_id": "task", "run_id": "run", "round_id": "r000001"} | identity))

    def test_real_trace_is_materialized_and_hidden_material_not_exposed(self):
        evidence = self.build()
        root = Path(evidence["root"])
        manifest = read_json(Path(evidence["manifest"]))
        raw = root / "worker-traces/r000001-t001/trace/protocol.jsonl"
        self.assertEqual(raw.read_bytes(), (self.branch / "trace/protocol.jsonl").read_bytes())
        self.assertIn(self.sid, evidence["evidence_ids"])
        self.assertIn(self.eid, evidence["evidence_ids"])
        self.assertIn(self.candidate, evidence["evidence_ids"])
        self.assertIn("worker:r000001-t001", evidence["evidence_ids"])
        self.assertTrue(any("protocol.jsonl" in name for name in manifest["files"]))
        self.assertFalse(any("oracle" in name or "final.json" in name for name in manifest["files"]))
        self.assertTrue(any(item.get("file") == "workspace/inputs.json" for item in manifest["unavailable"]))
        copied = Archive(root).source(self.candidate)
        self.assertEqual((copied / "candidate.py").read_bytes(), (self.root / "source/candidate.py").read_bytes())

    def test_snapshot_reuse_does_not_absorb_later_sources_or_rewrite_original(self):
        first = self.build()
        later = {"submission_id": "s-" + "3" * 32, "candidate_id": self.candidate,
                 "execution_id": "later", "phase": "search", "status": "failed"}
        self.archive.save(later)
        self.assertEqual(self.build(), first)
        self.assertNotIn(later["submission_id"], first["evidence_ids"])
        raw = Path(first["root"]) / "worker-traces/r000001-t001/prompt.txt"
        raw.write_text("tampered", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual((self.branch / "prompt.txt").read_text(), "actual worker instruction")

    def test_wrong_identity_extra_file_and_open_episode_rejected(self):
        self.build()
        with self.assertRaises(ValueError):
            self.build(run_id="other")
        (self.root / "view/untracked.txt").write_text("untracked", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.build()
        state = read_json(self.branch / "execution.json")
        state["ended_at"] = None
        atomic_json(self.branch / "execution.json", state)
        with self.assertRaises(ValueError):
            self.build(self.root / "open-view")

    def test_external_history_and_setup_failure_have_explicit_missing_raw(self):
        worker = {"task_id": "failed-setup", "round_id": "r000001", "record": "workers/missing", "execution_id": None,
                  "status": "setup_error", "submission_ids": []}
        result = self.build(workers=[worker])
        reasons = {row["reason"] for row in read_json(Path(result["manifest"]))["unavailable"]}
        self.assertIn("setup_error_no_episode", reasons)
        self.assertIn("external_or_unavailable_raw_episode", reasons)

    def test_worker_escape_and_forged_submission_binding_rejected(self):
        for patch in ({"record": "../../outside"}, {"submission_ids": []}, {"execution_id": "forged"},
                      {"round_id": "r000002"}, {"task_id": "different-assignment"}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.build(self.root / str(len(str(patch))), workers=[self.worker | patch])

    def test_future_archive_receipt_is_not_accepted_at_old_cutoff(self):
        row = self.archive.get(self.sid)
        row["assignment"] = {"run_id": "run", "round_id": "r000002"}
        self.archive.save(row)
        with self.assertRaises(ValueError):
            self.build()

    def test_symlink_is_rejected_when_supported(self):
        link = self.branch / "trace/protocol.jsonl"
        link.unlink()
        try:
            link.symlink_to(self.branch / "prompt.txt")
        except OSError:
            self.skipTest("OS does not permit unprivileged symlinks")
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
