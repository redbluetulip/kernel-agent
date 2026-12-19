"""Contract tests for evidence-bound Allocation Prompt evolution."""
from copy import deepcopy
import hashlib
import unittest

from prompt_evolution import paired_acceptance, policy_payload, validate_proposal


OLD = "Allocate based on the current search state."
NEW = "Allocate based on evidence; distinguish implementation failures from unsupported mechanisms."


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def proposal():
    return {"policy": NEW, "reason": "A failed implementation was treated as a failed idea.",
            "expected_change": "Ask for a bounded diagnostic when failure provenance is unclear.",
            "risks": "Diagnostics can consume the last useful execution budget.",
            "evidence_ids": ["run-a:r1:receipt"]}


def pair(task="a", before=1.0, after=1.1):
    def side(name, text, score):
        return {"run_id": f"{task}-{name}", "comparison_key": f"same-config-{task}",
                "policy_sha256": digest(text), "verified": True, "score": score,
                "cost": {"budget_tokens": 100, "active_seconds": 2.0, "search_gpu_seconds": 1.0}}
    return {"task_id": task, "split": "development",
            "baseline": side("parent", OLD, before), "challenger": side("child", NEW, after)}


class ProposalTests(unittest.TestCase):
    def test_edit_requires_evidence_and_returns_independent_copy(self):
        value = proposal()
        result = validate_proposal(value, OLD, {"run-a:r1:receipt": {"kind": "receipt"}})
        result["evidence_ids"].append("other")
        self.assertEqual(value["evidence_ids"], ["run-a:r1:receipt"])
        with self.assertRaisesRegex(ValueError, "unknown evidence"):
            validate_proposal(value, OLD, {})

    def test_no_change_is_explicit(self):
        value = {"policy": None, "reason": "No paired evidence supports a change.",
                 "expected_change": "", "risks": "", "evidence_ids": []}
        self.assertEqual(validate_proposal(value, OLD, {}), value)
        value["reason"] = " "
        with self.assertRaises(ValueError):
            validate_proposal(value, OLD, {})

    def test_cosmetic_change_and_invalid_contracts_rejected(self):
        mutations = [lambda p: p.update(policy="\r\n" + OLD.replace(" ", "  ") + "\n"),
                     lambda p: p.update(policy="x" * 16001),
                     lambda p: p.update(policy="\ud800"),
                     lambda p: p.update(evidence_ids=["run-a:r1:receipt"] * 2),
                     lambda p: p.update(evidence_ids=[]),
                     lambda p: p.update(risks=""),
                     lambda p: p.update(accept=True)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                value = proposal()
                mutate(value)
                with self.assertRaises(ValueError):
                    validate_proposal(value, OLD, {"run-a:r1:receipt": {}})


class AcceptanceTests(unittest.TestCase):
    def test_two_fresh_verified_tasks_accept(self):
        result = paired_acceptance([pair(), pair("b", before=-2.0, after=-1.8)])
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["mean_gain"], .15)
        self.assertEqual(result["totals"]["challenger"]["budget_tokens"], 200)
        self.assertEqual(result["challenger_policy_sha256"], digest(NEW))

    def test_no_pairs_and_tie_do_not_publish(self):
        self.assertEqual(paired_acceptance([])["reason"], "no_pairs")
        self.assertEqual(paired_acceptance([pair(after=1.0)])["reason"], "no_strict_mean_improvement")
        self.assertFalse(paired_acceptance([pair(before=0, after=.125)], {"min_mean_gain": .125})["accepted"])

    def test_mean_gain_cannot_hide_task_regression(self):
        pairs = [pair(after=2.0), pair("b", after=.9)]
        self.assertEqual(paired_acceptance(pairs)["reason"], "task_regression_exceeded")
        self.assertTrue(paired_acceptance(pairs, {"max_task_regression": .11})["accepted"])

    def test_unknown_or_failed_final_verification_rejects(self):
        value = pair()
        value["challenger"].update(verified=False, score=None)
        result = paired_acceptance([value])
        self.assertFalse(result["accepted"])
        self.assertIsNone(result["mean_gain"])
        self.assertIn("unverified", result["reason"])
        value["challenger"]["verified"] = None
        with self.assertRaises(ValueError):
            paired_acceptance([value])

    def test_holdout_rejected_even_with_gain(self):
        value = pair()
        value["split"] = "holdout"
        result = paired_acceptance([value])
        self.assertFalse(result["accepted"])
        self.assertIn("non_development", result["reason"])

    def test_actual_cost_gate_and_zero_baseline(self):
        value = pair()
        value["challenger"]["cost"]["budget_tokens"] = 130
        self.assertTrue(paired_acceptance([value])["accepted"])
        self.assertEqual(paired_acceptance([value], {"max_cost_ratio": 1.2})["reason"], "cost_ratio_exceeded")
        value["baseline"]["cost"]["search_gpu_seconds"] = 0
        self.assertFalse(paired_acceptance([value], {"max_cost_ratio": 2})["accepted"])

    def test_missing_unknown_or_invalid_measurements_never_become_zero(self):
        for field, invalid in [("score", float("nan")), ("score", float("inf")), ("score", True),
                               ("cost", None), ("cost", {}), ("cost", {"budget_tokens": 1})]:
            value = pair()
            value["challenger"][field] = invalid
            with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                paired_acceptance([value])
        for invalid in (None, -1, False, float("inf")):
            value = pair()
            value["challenger"]["cost"]["active_seconds"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                paired_acceptance([value])

    def test_identity_configuration_and_policy_must_match(self):
        mutations = [lambda p: p["challenger"].update(run_id=p["baseline"]["run_id"]),
                     lambda p: p["challenger"].update(comparison_key="different-budget"),
                     lambda p: p["challenger"].update(policy_sha256=digest(OLD)),
                     lambda p: p["challenger"].update(policy_sha256="not-a-hash")]
        for mutate in mutations:
            value = pair()
            mutate(value)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                paired_acceptance([value])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            paired_acceptance([pair(), pair()])
        second = pair("b")
        second["challenger"]["policy_sha256"] = digest("another child")
        with self.assertRaisesRegex(ValueError, "same policy"):
            paired_acceptance([pair(), second])

    def test_threshold_validation(self):
        for limits in ({"min_mean_gain": -1}, {"min_mean_gain": True}, {"max_task_regression": float("nan")},
                       {"max_cost_ratio": .9}, {"unrecognized": 1}, []):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                paired_acceptance([pair()], limits)


class PublicationTests(unittest.TestCase):
    def test_payload_is_bound_to_the_evaluated_policy(self):
        accepted = paired_acceptance([pair()])
        value = proposal()
        payload = policy_payload(value, parent_version="old-version", source_ids=["history-run"], acceptance=accepted)
        self.assertEqual(payload["policy_sha256"], digest(NEW))
        self.assertEqual(payload["kind"], "allocation_policy")
        accepted["accepted"] = False
        self.assertTrue(payload["acceptance"]["accepted"])
        with self.assertRaisesRegex(ValueError, "accepted"):
            policy_payload(value, parent_version=None, source_ids=["history-run"], acceptance=accepted)
        accepted = paired_acceptance([pair()])
        value["policy"] += " A different candidate."
        with self.assertRaisesRegex(ValueError, "different challenger"):
            policy_payload(value, parent_version=None, source_ids=["history-run"], acceptance=accepted)

    def test_no_change_and_no_source_cannot_publish(self):
        value = proposal()
        value["policy"] = None
        with self.assertRaisesRegex(ValueError, "no-change"):
            policy_payload(value, parent_version=None, source_ids=["history-run"], acceptance=paired_acceptance([pair()]))
        with self.assertRaises(ValueError):
            policy_payload(proposal(), parent_version=None, source_ids=[], acceptance=paired_acceptance([pair()]))


if __name__ == "__main__":
    unittest.main()
