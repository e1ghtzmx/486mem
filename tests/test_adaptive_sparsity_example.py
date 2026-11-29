"""Check retention budgets and one-pass ranking in the sparse example."""

import math
import unittest

from examples.adaptive_sparsity import select_arms, sparse_rank


class AdaptiveSparsityExampleTests(unittest.TestCase):
    def test_adaptive_redistributes_the_exact_fixed_budget(self):
        vectors = {
            "flat": {"a": 1, "b": 0.99, "c": 0.96, "d": 0.93, "e": 0.92},
            "peaked": {"a": 1, "b": 0.1},
            "two-only": {"a": 1, "b": 0.2},
            "one-only": {"a": 1},
            "empty": {},
        }
        arms = select_arms(vectors, fixed_k=2)
        self.assertEqual(arms["full"], vectors)
        self.assertEqual(sum(map(len, arms["fixed"].values())), 7)
        self.assertEqual(sum(map(len, arms["adaptive"].values())), 7)
        self.assertEqual(arms["adaptive"]["flat"], {"a": 1, "b": 0.99, "c": 0.96, "d": 0.93})
        self.assertEqual(arms["adaptive"]["peaked"], {"a": 1})
        self.assertEqual(arms["adaptive"]["two-only"], {"a": 1})
        self.assertEqual(arms["adaptive"]["empty"], {})

    def test_equal_weights_favor_distinct_records_and_stable_feature_ids(self):
        vectors = {"row-z": {"z": 1, "y": 1, "x": 1}, "row-a": {"c": 1, "b": 1, "a": 1}}
        expected = {"row-z": {"x": 1, "y": 1}, "row-a": {"a": 1, "b": 1}}
        arms = select_arms(vectors)
        self.assertEqual(arms["fixed"], expected)
        self.assertEqual(arms["adaptive"], expected)

    def test_invalid_weights_and_budgets_are_rejected(self):
        for weight in (0, -1, math.nan, math.inf):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                select_arms({"record": {"feature": weight}})
        for fixed_k in (0, -1, True, 1.5):
            with self.subTest(fixed_k=fixed_k), self.assertRaises(ValueError):
                select_arms({}, fixed_k=fixed_k)

    def test_sparse_cosine_orders_shared_features_and_breaks_ties_by_id(self):
        records = [{"id": key, "text": f"Source {key}"} for key in ("b", "zero", "exact", "a", "away")]
        vectors = {
            "b": {"shared": 1, "extra": 1},
            "zero": {},
            "exact": {"shared": 0.25},
            "a": {"shared": 10, "extra": 10},
            "away": {"different": 1},
        }
        result = sparse_rank({"shared": 2}, records, vectors)
        self.assertEqual([row["id"] for row in result], ["exact", "a", "b"])
        self.assertEqual(result[0]["text"], "Source exact")
        self.assertAlmostEqual(result[0]["similarity"], 1)
        self.assertAlmostEqual(result[1]["similarity"], 1 / math.sqrt(2))
        self.assertEqual(sparse_rank({}, records, vectors), [])
        self.assertEqual(sparse_rank({"other": 1}, records, vectors), [])
        self.assertEqual([row["id"] for row in sparse_rank({"different": 1}, records, vectors)], ["away"])
