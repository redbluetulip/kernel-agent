"""V1 memory lifecycle and evidence/visibility regression tests (CPU only)."""
from copy import deepcopy
import json
import unittest

from experience_evolution import apply_delta, empty_library, retrieve, validate_delta


def evidence():
    result = {}
    for ident, kind in (("a:allocation", "allocation"), ("a:receipt", "receipt"),
                        ("b:plan", "plan"), ("b:receipt", "receipt")):
        task = ident[0]
        result[ident] = {"task_id": task, "group": task, "split": "development",
                         "round_id": "r1", "artifact": f"/private/source/{ident}.json",
                         "kind": kind, "value": {"source": "PRIVATE_KERNEL_CODE"}}
    return result


def add(ident="diagnose-first", family="reduction", hardware="A100"):
    return {"status": "update", "reason": "Observed redundant branches",
            "operations": [{"op": "add", "id": ident, "reason": "Record a conditional lesson",
                            "entry": {"cue": "Two branches depend on one untested premise",
                                      "allocation_advice": "Allocate one slot to a discriminating diagnosis",
                                      "expected_effect": "At least one proposal tests the shared premise",
                                      "limitations": "An observation; diagnosis may cost more than exploration",
                                      "scope": {"task_families": [family], "hardware": [hardware]},
                                      "evidence_strength": "confounded",
                                      "support_ids": ["a:allocation", "a:receipt"],
                                      "counterevidence_ids": []}}]}


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.evidence = evidence()
        self.empty = empty_library()
        self.delta = add()
        self.library = apply_delta(self.empty, self.delta, self.evidence)

    def test_add_revise_retire_retains_old_evidence_and_input(self):
        original = deepcopy(self.library)
        delta = add()
        op = delta["operations"][0]
        op.update(op="revise", expected_revision=1)
        op["entry"]["cue"] = "Only when the premise has not already been tested"
        op["entry"]["support_ids"] = ["b:plan", "b:receipt"]
        op["entry"]["counterevidence_ids"] = ["a:receipt"]
        revised = apply_delta(self.library, delta, self.evidence)
        self.assertEqual(self.library, original)
        self.assertEqual(revised["revision"], 2)
        self.assertEqual(revised["entries"][0]["revision"], 2)
        self.assertNotIn("a:allocation", revised["entries"][0]["evidence"])
        self.assertIn("a:allocation", revised["history"][0]["evidence"])
        self.assertEqual(revised["entries"][0]["counterevidence_ids"], ["a:receipt"])
        retire = {"status": "update", "reason": "Repeated failures", "operations": [{
            "op": "retire", "id": "diagnose-first", "expected_revision": 2,
            "reason": "The observed condition was not sufficient",
            "evidence_ids": ["b:plan", "b:receipt"]}]}
        retired = apply_delta(revised, retire, self.evidence)
        self.assertEqual(retired["revision"], 3)
        self.assertEqual(len(retired["history"]), 2)
        self.assertEqual(retired["entries"][0]["status"], "retired")
        self.assertEqual(retrieve(retired, task_family="reduction", hardware="A100")["entries"], [])
        with self.assertRaises(ValueError):
            apply_delta(retired, retire, self.evidence)
        with self.assertRaises(ValueError):
            apply_delta(retired, add(), self.evidence)

    def test_no_entry_is_no_new_revision_and_returns_copy(self):
        no_entry = {"status": "no_entry", "reason": "No supported contrast", "operations": []}
        result = apply_delta(self.library, no_entry, {})
        self.assertEqual(result, self.library)
        result["entries"][0]["cue"] = "changed only in returned copy"
        self.assertNotEqual(result, self.library)
        no_entry["operations"] = self.delta["operations"]
        with self.assertRaises(ValueError):
            validate_delta(no_entry, self.library, self.evidence)

    def test_reject_unknown_heldout_and_incomplete_evidence(self):
        for mutation in ("unknown", "holdout", "missing_metadata", "no_result", "different_task", "kind_type"):
            with self.subTest(mutation=mutation):
                ev, delta = deepcopy(self.evidence), add()
                if mutation == "unknown":
                    delta["operations"][0]["entry"]["support_ids"].append("invented")
                elif mutation == "holdout":
                    ev["a:receipt"]["split"] = "holdout"
                elif mutation == "missing_metadata":
                    del ev["a:receipt"]["artifact"]
                elif mutation == "no_result":
                    ev["a:receipt"]["kind"] = "cost"
                elif mutation == "kind_type":
                    ev["a:receipt"]["kind"] = []
                else:
                    ev["a:receipt"]["task_id"] = "unrelated"
                with self.assertRaises(ValueError):
                    apply_delta(self.empty, delta, ev)

    def test_reject_stale_version_duplicates_and_causal_claim(self):
        delta = add()
        delta["operations"][0].update(op="revise", expected_revision=2)
        with self.assertRaises(ValueError):
            apply_delta(self.library, delta, self.evidence)
        delta = add()
        delta["operations"].append(deepcopy(delta["operations"][0]))
        with self.assertRaises(ValueError):
            validate_delta(delta, self.empty, self.evidence)
        delta = add()
        delta["operations"][0]["entry"]["evidence_strength"] = "causal"
        with self.assertRaises(ValueError):
            validate_delta(delta, self.empty, self.evidence)

    def test_retrieval_scope_omission_and_source_projection(self):
        lib = apply_delta(self.library, add("a-general", "*", "*"), self.evidence)
        lib = apply_delta(lib, add("z-other", "matmul", "H100"), self.evidence)
        result = retrieve(lib, task_family="reduction", hardware="A100", limit=1)
        self.assertEqual(result["eligible_count"], 2)
        self.assertEqual(result["omitted_count"], 1)
        self.assertEqual(result["entries"][0]["id"], "a-general")
        text = json.dumps(result)
        self.assertNotIn("/private/source", text)
        self.assertNotIn("PRIVATE_KERNEL_CODE", text)
        self.assertNotIn('"artifact"', text)
        self.assertNotIn('"history"', text)
        self.assertEqual(retrieve(lib, task_family="reduction", hardware="H100")["eligible_count"], 1)
        self.assertEqual(retrieve(lib, task_family="reduction", hardware="A100", limit=0)["omitted_count"], 2)

    def test_invalid_types_and_unsupported_fields_fail_visibly(self):
        for mutation in ("extra", "boolean_revision", "scope", "overlap", "list_id"):
            with self.subTest(mutation=mutation):
                delta = add()
                op = delta["operations"][0]
                if mutation == "extra":
                    op["entry"]["worker_command"] = "do something else"
                elif mutation == "boolean_revision":
                    op.update(op="revise", expected_revision=True)
                elif mutation == "scope":
                    op["entry"]["scope"]["hardware"] = ["*", "A100"]
                elif mutation == "overlap":
                    op["entry"]["counterevidence_ids"] = ["a:receipt"]
                else:
                    op["id"] = []
                with self.assertRaises(ValueError):
                    validate_delta(delta, self.library, self.evidence)
        for limit in (-1, True, 65, "1"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                retrieve(self.library, task_family="reduction", hardware="A100", limit=limit)

    def test_normalized_delta_and_projection_do_not_alias_inputs(self):
        normalized = validate_delta(self.delta, self.empty, self.evidence)
        normalized["operations"][0]["entry"]["scope"]["hardware"].append("H100")
        self.assertEqual(self.delta["operations"][0]["entry"]["scope"]["hardware"], ["A100"])
        result = retrieve(self.library, task_family="reduction", hardware="A100")
        result["entries"][0]["support_ids"].clear()
        self.assertTrue(self.library["entries"][0]["support_ids"])
        self.assertEqual(self.empty, empty_library())


if __name__ == "__main__":
    unittest.main()
