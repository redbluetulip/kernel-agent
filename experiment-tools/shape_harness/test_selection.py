"""CPU behavior tests for parent selection and bounded candidate retention."""
import copy
import math
import random
import unittest

from shape_harness.selection import POLICIES, active_pool, select_parent, selection_probabilities


SHAPES = ["small", "large"]
WEIGHTS = {"small": 0.5, "large": 0.5}


def candidate(ident, times, family="root", created=0):
    return {"id": ident, "latencies_us": dict(zip(SHAPES, times)),
            "family_id": family, "created_index": created}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [candidate("small", (1, 10), created=0),
                           candidate("large", (10, 1), created=1),
                           candidate("balanced", (3, 3), created=2)]

    def probabilities(self, **kwargs):
        return selection_probabilities(self.candidates, SHAPES, WEIGHTS, **kwargs)

    def test_shape_softmax_retains_balanced_nonchampion_probability(self):
        probs = self.probabilities(epsilon=0)
        self.assertAlmostEqual(sum(probs.values()), 1)
        self.assertAlmostEqual(probs["small"], probs["large"])
        self.assertGreater(probs["balanced"], 0)
        self.assertGreater(probs["small"], probs["balanced"])

    def test_aggregate_best_uses_geometric_not_arithmetic_latency(self):
        candidates = [candidate("a", (1, 100)), candidate("b", (11, 11), created=1)]
        probs = selection_probabilities(candidates, SHAPES, WEIGHTS, policy="aggregate_best")
        self.assertEqual(probs, {"a": 1, "b": 0})

    def test_exploration_probability_floor(self):
        self.candidates.append(candidate("slow", (1e100, 1e100), created=3))
        probs = self.probabilities(epsilon=0.2)
        self.assertGreaterEqual(min(probs.values()), 0.2 / 4 - 1e-15)

    def test_full_exploration_equals_uniform(self):
        self.assertEqual(self.probabilities(epsilon=1), self.probabilities(policy="uniform"))

    def test_frontier_excludes_nonchampion_and_uses_shape_weights(self):
        probs = selection_probabilities(self.candidates, SHAPES, {"small": 0.9, "large": 0.1},
                                        policy="gepa_frontier")
        self.assertEqual(probs, {"small": 0.9, "large": 0.1, "balanced": 0})

    def test_frontier_ties_count_key_appearances(self):
        rows = [candidate("a", (1, 9)), candidate("b", (1, 8), created=1),
                candidate("c", (9, 1), created=2)]
        probs = selection_probabilities(rows, SHAPES, WEIGHTS, policy="gepa_frontier")
        self.assertEqual(probs, {"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})

    def test_shape_specific_unit_scaling_does_not_change_policy(self):
        changed = copy.deepcopy(self.candidates)
        for row in changed:
            row["latencies_us"]["small"] *= 1e150
            row["latencies_us"]["large"] *= 1e-150
        for policy in POLICIES:
            with self.subTest(policy=policy):
                original = self.probabilities(policy=policy)
                scaled = selection_probabilities(changed, SHAPES, WEIGHTS, policy=policy)
                for ident in original:
                    self.assertAlmostEqual(original[ident], scaled[ident], places=12)

    def test_stable_extreme_values_and_temperature(self):
        rows = [candidate("a", (1e-300, 1e300)), candidate("b", (1e300, 1e-300), created=1)]
        for tau in (5e-324, 1e-6, 1, 1e300):
            with self.subTest(tau=tau):
                probs = selection_probabilities(rows, SHAPES, WEIGHTS, temperature=tau)
                self.assertTrue(all(math.isfinite(p) for p in probs.values()))
                self.assertEqual(probs, {"a": 0.5, "b": 0.5})

    def test_rng_checkpoint_and_input_order_are_replayable(self):
        rng = random.Random(34)
        saved = rng.getstate()
        first = select_parent(self.candidates, SHAPES, WEIGHTS, rng=rng)
        rng.setstate(saved)
        repeated = select_parent(list(reversed(self.candidates)), SHAPES, WEIGHTS, rng=rng)
        self.assertEqual(first, repeated)
        self.assertIn("probabilities", first)
        self.assertFalse(any("target" in name for name in first))

    def test_selection_never_uses_global_random_state(self):
        before = random.getstate()
        select_parent(self.candidates, SHAPES, WEIGHTS, rng=random.Random(10))
        self.assertEqual(before, random.getstate())

    def test_zero_mass_candidate_is_not_selected_at_zero_draw(self):
        class ZeroRandom(random.Random):
            def random(self):
                return 0.0
        rows = [candidate("slow", (100, 100)), candidate("fast", (1, 1), created=1)]
        selected = select_parent(rows, SHAPES, WEIGHTS, policy="aggregate_best", rng=ZeroRandom())
        self.assertEqual(selected["parent_id"], "fast")

    def test_tie_breaking_prefers_earlier_candidate_then_id(self):
        rows = [candidate("z", (1, 1), created=1), candidate("b", (1, 1)), candidate("a", (1, 1))]
        probs = selection_probabilities(rows, SHAPES, WEIGHTS, policy="aggregate_best")
        self.assertEqual(probs["a"], 1)
        self.assertEqual(active_pool(rows, SHAPES, WEIGHTS, 1), ["a"])

    def test_pool_preserves_balanced_incumbent_with_no_shape_win(self):
        self.assertEqual(active_pool(self.candidates, SHAPES, WEIGHTS, 1), ["balanced"])
        pool = active_pool(self.candidates, SHAPES, WEIGHTS, 2)
        self.assertEqual(pool[0], "balanced")
        self.assertEqual(len(pool), 2)
        self.assertIn(pool[1], {"small", "large"})

    def test_pool_preserves_dominated_seed_family_for_exploration(self):
        rows = [candidate("balanced", (10, 10), "family_a"),
                candidate("small", (5, 30), "family_a", 1),
                candidate("large", (30, 5), "family_a", 2),
                candidate("other_root", (100, 100), "family_b", 3)]
        pool = active_pool(rows, SHAPES, WEIGHTS, 3)
        self.assertEqual(pool[0], "balanced")
        self.assertIn("other_root", pool)
        self.assertTrue("small" in pool or "large" in pool)
        self.assertEqual(len(pool), 3)

    def test_pool_cap_is_hard_even_with_many_shape_champions(self):
        shapes = [str(i) for i in range(12)]
        weights = {s: 1 / 12 for s in shapes}
        rows = [{"id": s, "family_id": s, "created_index": i,
                 "latencies_us": {other: (1 if other == s else 10) for other in shapes}}
                for i, s in enumerate(shapes)]
        pool = active_pool(rows, shapes, weights, 4)
        self.assertEqual(len(pool), 4)
        self.assertEqual(len(set(pool)), 4)

    def test_pool_input_order_invariance_and_no_mutation(self):
        rows = self.candidates + [candidate("other_root", (100, 100), "other", 4)]
        frozen = copy.deepcopy(rows)
        pool = active_pool(rows, SHAPES, WEIGHTS, 3)
        self.assertEqual(pool, active_pool(list(reversed(rows)), SHAPES, WEIGHTS, 3))
        self.assertEqual(rows, frozen)

    def test_empty_and_single_candidate_contracts(self):
        self.assertEqual(active_pool([], SHAPES, WEIGHTS, 2), [])
        with self.assertRaises(ValueError):
            selection_probabilities([], SHAPES, WEIGHTS)
        for policy in POLICIES:
            self.assertEqual(selection_probabilities(self.candidates[:1], SHAPES, WEIGHTS, policy=policy),
                             {"small": 1})

    def test_bad_timing_and_manifest_rejected(self):
        bad_values = [0, -1, True, float("nan"), float("inf"), "10"]
        for value in bad_values:
            row = candidate("a", (value, 1))
            with self.subTest(value=value), self.assertRaises(ValueError):
                selection_probabilities([row], SHAPES, WEIGHTS)
        bad = candidate("missing", (1, 2))
        del bad["latencies_us"]["large"]
        with self.assertRaises(ValueError):
            active_pool([bad], SHAPES, WEIGHTS, 3)
        with self.assertRaises(ValueError):
            selection_probabilities(self.candidates, ["small", "small"], WEIGHTS)

    def test_bad_candidate_identity_rejected(self):
        for field, value in (("id", ""), ("family_id", ""), ("created_index", True), ("created_index", -1)):
            row = candidate("a", (1, 2)); row[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                active_pool([row], SHAPES, WEIGHTS, 1)
        with self.assertRaises(ValueError):
            active_pool([self.candidates[0], self.candidates[0]], SHAPES, WEIGHTS, 3)

    def test_bad_weights_and_policy_parameters_rejected(self):
        for weights in ({"small": 1, "large": 1}, {"small": 1, "large": 0},
                        {"small": 0.5}, {"small": True, "large": 0.5}):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                selection_probabilities(self.candidates, SHAPES, weights)
        for params in ({"temperature": 0}, {"temperature": float("nan")}, {"epsilon": -0.1},
                       {"epsilon": 1.1}, {"epsilon": True}, {"policy": "conflict"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.probabilities(**params)
        for capacity in (0, -1, True, 2.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                active_pool(self.candidates, SHAPES, WEIGHTS, capacity)


if __name__ == "__main__":
    unittest.main()
