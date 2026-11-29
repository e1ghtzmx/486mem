import copy
import math
import unittest

from examples.hybrid_retrieval import lexical_rank, weighted_fusion


class HybridRetrievalExampleTest(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"id": "keys", "text": "民宿把钥匙挂件照片贴在挂钩旁，退房的人对照挂回。"},
            {"id": "tools", "text": "戏剧社提醒大家收好钳子，等散场以后统一装箱。"},
            {"id": "code", "text": "The recorded incident was QX19, version 2."},
        ]

    def test_lexical_query_finds_distinctive_original_terms(self):
        original = copy.deepcopy(self.records)
        result = lexical_rank("民宿 钥匙挂件照片", iter(self.records), limit=1)
        self.assertEqual([row["id"] for row in result], ["keys"])
        self.assertGreater(result[0]["score"], 0)
        self.assertEqual(result[0]["text"], self.records[0]["text"])
        self.assertEqual(lexical_rank("qx19", self.records)[0]["id"], "code")
        self.assertEqual(lexical_rank("不存在的歌剧院", self.records), [])
        self.assertEqual(lexical_rank("", self.records), [])
        self.assertEqual(self.records, original)

    def test_fusion_uses_shared_lists_with_weight_dependent_order(self):
        a, b, c = self.records
        lexical = [a, b, c]
        semantic = [b, a, c]
        original = copy.deepcopy([lexical, semantic])
        fixed = weighted_fusion(iter(lexical), iter(semantic), 0.5, limit=2)
        dynamic = weighted_fusion(iter(lexical), iter(semantic), 0.2, limit=2)
        self.assertEqual([row["id"] for row in fixed], ["keys", "tools"])
        self.assertEqual([row["id"] for row in dynamic], ["tools", "keys"])
        self.assertEqual([lexical, semantic], original)
        self.assertTrue(set(row["id"] for row in fixed + dynamic) <= {a["id"], b["id"], c["id"]})

    def test_fusion_deduplicates_and_zero_weights_exclude_the_other_route(self):
        a, b, c = self.records
        result = weighted_fusion([a, a, b], [c], 1)
        self.assertEqual([row["id"] for row in result], ["keys", "tools"])
        self.assertAlmostEqual(result[1]["score"], 1 / 62)
        self.assertEqual(weighted_fusion([a], [c], 0)[0]["id"], "code")
        self.assertEqual(weighted_fusion([a], [], 0), [])
        self.assertEqual(weighted_fusion([], [], 0.5), [])

    def test_invalid_weights_records_and_budgets_fail_visibly(self):
        for weight in (-1, 1.1, math.nan, math.inf, True, "0.5"):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                weighted_fusion([], [], weight)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                lexical_rank("钥匙", self.records, limit=limit)
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                weighted_fusion([], [], 0.5, limit=limit)
        with self.assertRaises(ValueError):
            lexical_rank("钥匙", [self.records[0], self.records[0]])
        with self.assertRaises(ValueError):
            weighted_fusion([self.records[0]], [{"id": "keys", "text": "different source"}], 1)
        with self.assertRaises(ValueError):
            lexical_rank(None, self.records)


if __name__ == "__main__":
    unittest.main()
