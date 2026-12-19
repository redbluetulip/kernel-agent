import copy
import hashlib
import math
import unittest
from dataclasses import asdict

from conflict_search.core import Search, replay


def digest(name):
    return hashlib.sha256(name.encode()).hexdigest()


def put(search, name, values, parent=None):
    return search.add(name, parent, digest(name), dict(zip(search.shapes, values)))


def result(values, shapes=("small", "large")):
    return {"mode": "evaluate", "all_pass": True,
            "shapes": {s: {"all_pass": True, "candidate": {"median_us": t}}
                       for s, t in zip(shapes, values)}}


class SearchTests(unittest.TestCase):
    def make(self, **kwargs):
        return Search(("small", "large"), (100, 100), **kwargs)

    def test_complementary_specialists_do_not_replace_measured_incumbent(self):
        search = self.make(capacity=3)
        put(search, "balanced", (100, 100))
        put(search, "small", (70, 150), "balanced")
        put(search, "large", (150, 70), "balanced")
        report = search.report()
        self.assertEqual(set(report["active_pool"]), {"balanced", "small", "large"})
        self.assertEqual(report["best_measured_program"], "balanced")
        self.assertAlmostEqual(report["best_measured_log_speedup"], 0)
        self.assertGreater(report["diagnostic_only_envelope_log_speedup"], 0)
        self.assertFalse(report["envelope_is_measured_dispatch"])

    def test_actual_composed_candidate_must_be_evaluated(self):
        search = self.make()
        put(search, "root", (100, 100))
        put(search, "small", (70, 150), "root")
        put(search, "large", (150, 70), "root")
        self.assertEqual(search.incumbent().id, "root")
        put(search, "measured_dispatch", (73, 74), "root")
        self.assertEqual(search.incumbent().id, "measured_dispatch")
        self.assertAlmostEqual(math.exp(search.log_score(search.incumbent())), 100 / math.sqrt(73 * 74))

    def test_pool_cap_keeps_incumbent_and_archive(self):
        search = self.make(capacity=2)
        put(search, "root", (100, 100))
        put(search, "small", (70, 150), "root")
        put(search, "large", (150, 70), "root")
        self.assertEqual(len(search.pool()), 2)
        self.assertIn("root", [c.id for c in search.pool()])
        self.assertEqual(len(search.archive), 3)

    def test_conflicts_require_actual_lineage_and_sufficient_support(self):
        search = self.make(min_support=2)
        put(search, "root", (100, 100))
        put(search, "unrelated", (90, 120))
        self.assertEqual(search.support, [0, 0])
        put(search, "a", (80, 120), "root")
        self.assertIsNone(search.conflict_rates()[0][1])
        put(search, "b", (75, 130), "root")
        self.assertEqual(search.conflict_rates()[0][1], 1)
        self.assertIsNone(search.conflict_rates()[1][0])
        self.assertEqual(len(search.edges), 2)

    def test_noise_sized_changes_do_not_create_conflicts(self):
        search = self.make(min_support=1, relative_threshold=0.03)
        put(search, "root", (100, 100))
        put(search, "noise", (98, 102), "root")
        self.assertEqual(search.support, [0, 0])
        self.assertEqual(search.edges[0]["improved"], [])
        self.assertEqual(search.edges[0]["regressed"], [])

    def test_conflict_signal_changes_target_priority(self):
        search = self.make(min_support=1)
        put(search, "root", (100, 100))
        put(search, "child", (80, 130), "root")
        gap = search.choose("gap").target_priorities
        conflict = search.choose("conflict").target_priorities
        self.assertGreater(conflict[0], gap[0])
        self.assertEqual(conflict[1], gap[1])

    def test_zero_weight_is_exact_policy_ablation(self):
        left, right = self.make(seed=19), self.make(seed=19, conflict_weight=0)
        for search in (left, right):
            put(search, "root", (100, 100))
            put(search, "small", (70, 150), "root")
            put(search, "large", (150, 70), "root")
        for _ in range(40):
            a, b = asdict(left.choose("gap")), asdict(right.choose("conflict"))
            a.pop("policy"); b.pop("policy")
            self.assertEqual(a, b)

    def test_single_shape_has_no_cross_shape_conflict_bonus(self):
        left = Search(("only",), (100,), min_support=1, seed=9)
        right = Search(("only",), (100,), min_support=1, seed=9)
        for search in (left, right):
            put(search, "root", (100,))
            put(search, "child", (80,), "root")
        a, b = asdict(left.choose("gap")), asdict(right.choose("conflict"))
        a.pop("policy"); b.pop("policy")
        self.assertEqual(a, b)

    def test_duplicate_source_cannot_inflate_conflict_or_frontier(self):
        search = self.make()
        put(search, "root", (100, 100))
        self.assertFalse(search.add("copy", "root", digest("root"), {"small": 50, "large": 200}))
        self.assertEqual(len(search.archive), 1)
        self.assertEqual(search.support, [0, 0])

    def test_reject_incomplete_nonfinite_or_nonpositive_timings_atomically(self):
        for timings in ({"small": 1}, {"small": 1, "large": float("nan")},
                        {"small": 1, "large": float("inf")}, {"small": 1, "large": 0},
                        {"small": 1, "large": -2}, {"small": True, "large": 1}):
            search = self.make()
            with self.assertRaises(ValueError):
                search.add("bad", None, digest("bad"), timings)
            self.assertEqual(search.archive, {})

    def test_adapter_rejects_failures_and_profile_results(self):
        search = self.make()
        meta = {"ident": "x", "parent_id": None, "source_sha256": digest("x")}
        failed = result((50, 50)); failed["all_pass"] = False
        self.assertEqual(search.observe_evaluator(failed, **meta), "failed_correctness_or_execution")
        failed = result((50, 50)); failed["returncode"] = 1
        self.assertEqual(search.observe_evaluator(failed, **meta), "failed_correctness_or_execution")
        profile = result((50, 50)); profile["mode"] = "profile"
        with self.assertRaises(ValueError):
            search.observe_evaluator(profile, **meta)
        inconsistent = result((50, 50)); inconsistent["shapes"]["small"]["all_pass"] = False
        with self.assertRaises(ValueError):
            search.observe_evaluator(inconsistent, **meta)
        self.assertFalse(search.archive)

    def test_adapter_orders_shapes_by_manifest(self):
        search = self.make()
        raw = result((120, 70), shapes=("large", "small"))
        search.observe_evaluator(raw, ident="x", parent_id=None, source_sha256=digest("x"))
        self.assertEqual(search.archive["x"].latency_us, (70, 120))
        raw["shapes"]["small"]["candidate"]["median_us"] = 999
        self.assertEqual(search.archive["x"].latency_us, (70, 120))

    def test_unknown_parent_never_inferred(self):
        search = self.make()
        put(search, "root", (100, 100))
        with self.assertRaises(ValueError):
            put(search, "bad", (80, 120), "missing")
        self.assertEqual(len(search.archive), 1)

    def test_replay_has_no_future_leakage(self):
        trace = {"config": {"shapes": ["small", "large"], "reference_us": [100, 100]},
                 "evaluations": [{"id": "root", "parent_id": None, "source_sha256": digest("root"),
                                   "result": result((100, 100))},
                                  {"id": "next", "parent_id": "root", "source_sha256": digest("next"),
                                   "result": result((70, 70))}]}
        frozen = copy.deepcopy(trace)
        output = replay(trace, "conflict")
        self.assertEqual(output["events"][1]["recommendation_before_observation"]["active_pool"], ("root",))
        self.assertEqual(output["report"]["best_measured_program"], "next")
        self.assertEqual(trace, frozen)
        self.assertEqual(output["mode"], "offline_replay_not_policy_effectiveness")

    def test_simple_and_gepa_style_decision_contract(self):
        search = self.make()
        put(search, "root", (100, 100))
        put(search, "small", (70, 150), "root")
        self.assertEqual(search.choose("simple").targets, ("small", "large"))
        self.assertEqual(search.choose("simple").parent_id, "root")
        decision = search.choose("gepa_style")
        self.assertEqual(len(decision.targets), 1)
        self.assertIn(decision.parent_id, decision.active_pool)

    def test_invalid_configuration_and_empty_state(self):
        for config in ({"capacity": 1}, {"min_support": 0}, {"weights": ()},
                       {"conflict_weight": -1}, {"exploration_mass": 0},
                       {"relative_threshold": float("nan")}):
            with self.assertRaises(ValueError):
                self.make(**config)
        with self.assertRaises(ValueError):
            self.make().choose("conflict")


if __name__ == "__main__":
    unittest.main()
