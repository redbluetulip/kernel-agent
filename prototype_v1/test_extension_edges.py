"""Independent CPU regression for extension isolation, failures, and recovery."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from gdn import cpu_config
from extension import configure_extension, ExtensionRuntime, validate_allocation
from experience_evolution import empty_library
from learning_store import LearningStore
from planner import configure_planner
from planner_controller import PlannerRun
from shape_harness.storage import atomic_json, read_json


class ExtensionEdges(unittest.TestCase):
    def setUp(self):
        scratch = Path(tempfile.gettempdir())
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="extension-edges-", dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def config(self, *, rounds=1, mode="dynamic", intra=False, tokens=6000):
        cfg = cpu_config({"noncached_tokens": tokens, "active_seconds": 90, "wall_seconds": 180}, "extension")
        cfg["evaluator"]["global_gpu_lock"] = str(self.root / "isolated-fixture.lock")
        cfg["planner"] = {"mode": "p1", "proposer_count": 2, "max_workers": 1, "max_rounds": rounds,
                          "extension": {"allocation_mode": mode, "intra_task": intra,
                                        "task_family": "test-family", "split": "development"}}
        return cfg

    def test_store_isolation_cas_idempotence_and_old_version(self):
        root = self.root / "store"
        experience, prompt = LearningStore(root, "experience"), LearningStore(root, "prompt")
        provenance = {"training_groups": ["train"], "source_digest": "fixture-source"}
        first = experience.publish(empty_library(), parent=None, provenance=provenance)
        self.assertIsNone(prompt.head())
        self.assertIsNone(prompt.read())
        self.assertEqual(experience.publish(empty_library(), parent=None, provenance=provenance), first)
        self.assertEqual(len(list((experience.root / "versions").glob("*.json"))), 1)
        second_payload = {**empty_library(), "revision": 1}
        second = experience.publish(second_payload, parent=first, provenance=provenance)
        with self.assertRaisesRegex(ValueError, "HEAD changed"):
            experience.publish({**empty_library(), "revision": 2}, parent=first, provenance=provenance)
        self.assertEqual(experience.head(), second)
        self.assertEqual(experience.read(first)["payload"]["revision"], 0)
        pv = prompt.publish({"policy": "independently evolved"}, parent=None, provenance=provenance)
        self.assertNotEqual(pv, first)
        self.assertEqual(experience.head(), second)
        self.assertEqual(prompt.read()["payload"], {"policy": "independently evolved"})
        with self.assertRaises(FileNotFoundError):
            prompt.read(first)
        atomic_json(prompt.root / "versions" / (first + ".json"),
                    read_json(experience.root / "versions" / (first + ".json")))
        with self.assertRaisesRegex(ValueError, "integrity"):
            prompt.read(first)
        with self.assertRaises(ValueError):
            LearningStore(root, "unknown")

    def test_store_rejects_payload_tampering_and_version_paths(self):
        store = LearningStore(self.root / "store", "experience")
        version = store.publish(empty_library(), parent=None, provenance={})
        target = store.root / "versions" / (version + ".json")
        doc = read_json(target)
        doc["payload"]["revision"] = 500
        atomic_json(target, doc)
        with self.assertRaisesRegex(ValueError, "integrity"):
            store.read(version)
        with self.assertRaises(ValueError):
            store.publish(empty_library(), parent=None, provenance={})
        for invalid in ("../HEAD", "ab", 3, "A" * 64):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                store.read(invalid)

    def test_runtime_freezes_learning_and_detects_snapshot_mutation(self):
        cfg = self.config(mode="experience")
        store = LearningStore(self.root / "store", "experience")
        provenance = {"training_groups": ["training"], "evidence_kind": cfg["evidence_kind"]}
        first = store.publish(empty_library(), parent=None, provenance=provenance)
        cfg["planner"]["extension"]["learning_store"] = str(self.root / "store")
        configure_extension(cfg, self.root)
        run = SimpleNamespace(config=cfg, settings=cfg["planner"], root=self.root / "run", fingerprint="frozen-fixture")
        runtime = ExtensionRuntime(run)
        runtime.prepare()
        store.publish({**empty_library(), "revision": 1}, parent=first, provenance=provenance)
        resumed = ExtensionRuntime(run)
        resumed.prepare()
        self.assertEqual(resumed.snapshot["learning"]["version"], first)
        doc = read_json(run.root / "extension/snapshot.json")
        doc["templates"]["allocation_policy"] += "unapproved edit"
        atomic_json(run.root / "extension/snapshot.json", doc)
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            ExtensionRuntime(run).prepare()

    def test_configuration_rejects_modes_types_and_unfrozen_holdout(self):
        changes = ({"allocation_mode": "unknown"}, {"unexpected": True}, {"intra_task": 1},
                   {"task_family": ""}, {"split": "test"},
                   {"allocation_mode": "experience"}, {"allocation_mode": "prompt", "learning_store": 7},
                   {"allocation_mode": "experience", "learning_store": "store", "split": "holdout"})
        for change in changes:
            with self.subTest(change=change):
                cfg = self.config()
                cfg["planner"]["extension"].update(change)
                with self.assertRaises(ValueError):
                    configure_extension(cfg, self.root)
        cfg = self.config()
        cfg["planner"]["mode"] = "p0"
        with self.assertRaises(ValueError):
            configure_extension(cfg, self.root)
        cfg = self.config()
        cfg["agent"]["readable_roots"] = [str(self.root)]
        with self.assertRaises(ValueError):
            configure_extension(cfg, self.root)

    def test_invalid_config_values_raise_validation_errors(self):
        for mode in ([], {}, 3):
            with self.subTest(mode=mode):
                cfg = self.config()
                cfg["planner"]["extension"]["allocation_mode"] = mode
                with self.assertRaises(ValueError):
                    configure_extension(cfg, self.root)
        cfg = self.config(mode="experience")
        cfg["planner"]["extension"].update(learning_store="store", learning_version=3)
        with self.assertRaises(ValueError):
            configure_extension(cfg, self.root)

    def test_allocator_rejects_bad_slots_and_unseen_evidence(self):
        index = self.root / "index.json"
        atomic_json(index, {"candidate-1": {"source": "readonly"}})
        context = {"allocation_slots": ["proposer-001", "proposer-002"], "archive": {"index": str(index)},
                   "knowledge": {"entries": {"known": {}}}, "experiences": {"entries": [{"id": "learned"}]}}
        value = {"reason": "Diagnostic uncertainty", "assignments": [
            {"slot": slot, "perspective": "diagnosis", "instruction": "Test a premise", "rationale": "Limited evidence",
             "evidence_ids": ["candidate-1", "known", "learned"]} for slot in context["allocation_slots"]]}
        self.assertEqual(validate_allocation(value, context), value)
        for mutation in ("duplicate", "unknown", "missing", "reference", "duplicate_reference", "empty"):
            bad = deepcopy(value)
            if mutation == "duplicate":
                bad["assignments"][1]["slot"] = "proposer-001"
            elif mutation == "unknown":
                bad["assignments"][0]["slot"] = "worker-001"
            elif mutation == "missing":
                bad["assignments"].pop()
            elif mutation == "reference":
                bad["assignments"][0]["evidence_ids"] = ["future-round"]
            elif mutation == "duplicate_reference":
                bad["assignments"][0]["evidence_ids"] = ["known", "known"]
            else:
                bad["assignments"][0]["instruction"] = "  "
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_allocation(bad, context)

    def test_dynamic_resume_reuses_settled_allocator_when_checkpoint_lags(self):
        class PauseAfterAllocation(PlannerRun):
            def plan(self, rd):
                self.extension.allocate(rd)
                raise KeyboardInterrupt

        cfg = self.config()
        configure_planner(cfg, self.root)
        root = self.root / "resume"
        with self.assertRaises(KeyboardInterrupt):
            PauseAfterAllocation(cfg, root).run()
        before = read_json(root / "execution.json")
        self.assertEqual([row["role"] for row in before["calls"]], ["allocator"])
        allocator = deepcopy(before["calls"][0])
        protocol = root / allocator["record"] / "trace/protocol.jsonl"
        protocol_bytes = protocol.read_bytes()
        # Simulate interruption between settled role and the allocation checkpoint.
        before["round"].pop("allocation")
        atomic_json(root / "execution.json", before)
        state = PlannerRun(cfg, root).run(resume=True)
        self.assertEqual(state["status"], "verified")
        self.assertEqual([c for c in state["calls"] if c["role"] == "allocator"], [allocator])
        self.assertEqual(protocol.read_bytes(), protocol_bytes)
        self.assertEqual(state["used"]["budget_tokens"], 130 * 5)
        self.assertEqual(len(list((root / "planning/r000001/calls").glob("allocator*"))), 1)

    def test_invalid_analyzer_preserves_previous_knowledge_for_next_round(self):
        class BadLaterAnalyzer(PlannerRun):
            def invoke(self, call):
                super().invoke(call)
                if call["role"] == "intra_analyzer" and call["round_id"] != "r000001":
                    atomic_json(self.root / call["record"] / "workspace/result.json", {"invented": "knowledge"})

        cfg = self.config(rounds=3, intra=True)
        configure_planner(cfg, self.root)
        root = self.root / "bad-analyzer"
        state = BadLaterAnalyzer(cfg, root).run()
        self.assertEqual(state["status"], "verified")
        self.assertEqual(state["knowledge"]["version"], 1)
        second = read_json(root / "planning/r000002/view/knowledge.json")
        third = read_json(root / "planning/r000003/view/knowledge.json")
        self.assertEqual(second, third)
        calls = [c for c in state["calls"] if c["role"] == "intra_analyzer"]
        self.assertEqual([c["status"] for c in calls], ["completed", "invalid_output", "invalid_output"])
        self.assertEqual(read_json(root / calls[1]["record"] / "output.raw.json"), {"invented": "knowledge"})
        self.assertEqual(len(list((root / "extension/knowledge").glob("*.json"))), 1)

    def test_insufficient_round_budget_never_calls_model(self):
        cfg = self.config(intra=True, tokens=1)
        configure_planner(cfg, self.root)
        root = self.root / "no-budget"
        state = PlannerRun(cfg, root).run()
        self.assertEqual(state["calls"], [])
        self.assertEqual(state["workers"], [])
        self.assertEqual(state["stop_reason"], "budget_exhausted")
        self.assertEqual(state["used"]["budget_tokens"], 0)
        self.assertFalse(list(root.glob("planning/*/calls/*/trace/protocol.jsonl")))


if __name__ == "__main__":
    unittest.main()
