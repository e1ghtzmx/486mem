"""Offline checks for the isolated memory-neighbor prototype."""

import json
import math
import unittest

from examples.relation_vectors import (
    abstraction_messages, decision_messages, load_cases, parse_abstraction, parse_decision, rank_neighbors,
)


class RelationVectorsExampleTests(unittest.TestCase):
    def test_one_cosine_ranking_returns_three_neighbors_in_stable_order(self):
        records = [{"id": key, "text": key} for key in ("scale", "exact", "tie-b", "tie-a", "away")]
        vectors = [(100, 100), (2, 0), (1, 1), (1, 1), (-1, 0)]
        result = rank_neighbors((9, 0), records, vectors)
        self.assertEqual([row["id"] for row in result], ["exact", "scale", "tie-a"])
        self.assertAlmostEqual(result[0]["similarity"], 1)
        for invalid in ((0, 0), (math.nan, 1), (1, 1, 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rank_neighbors((1, 0), records[:1], [invalid])
        with self.assertRaises(ValueError):
            rank_neighbors((1, 0), records, vectors[:1])

    def test_method_summary_uses_a_quote_from_only_that_record(self):
        source = "标签贴在柜子里面。关上门以后找钥匙的人还是看不见。"
        messages = abstraction_messages(source)
        self.assertEqual(json.loads(messages[1]["content"]), {"text": source})
        result = {"summary": "提示贴在柜内，门关上后看不见。", "quote": "关上门以后找钥匙的人还是看不见"}
        self.assertEqual(parse_abstraction(result, source), result)
        with self.assertRaises(ValueError):
            parse_abstraction({**result, "quote": "把标签贴在门外"}, source)

    def test_judge_sees_only_raw_records_and_checks_each_role_separately(self):
        anchor = {"id": "a", "text": "工具挂钩旁边画了轮廓。"}
        candidates = [
            {"id": "b", "text": "钥匙挂回照片对应的位置。", "similarity": 0.6},
            {"id": "c", "text": "色块大小相同，几种零件还是放错。", "similarity": 0.9},
        ]
        visible = json.loads(decision_messages(anchor, candidates)[1]["content"])
        self.assertEqual(visible, {"anchor": anchor["text"], "candidates": [
            {"id": "b", "text": candidates[0]["text"]}, {"id": "c", "text": candidates[1]["text"]},
        ]})
        result = {"transfer_id": "b", "transfer_quote": "照片对应的位置", "counterexample_id": "c",
                  "counterexample_quote": "几种零件还是放错"}
        self.assertEqual(parse_decision(result, candidates), result)
        for patch in ({"counterexample_quote": "照片对应的位置"}, {"transfer_id": "a"},
                      {"counterexample_id": "b", "counterexample_quote": "照片对应的位置"}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                parse_decision({**result, **patch}, candidates)
        empty = {"transfer_id": None, "transfer_quote": "", "counterexample_id": None, "counterexample_quote": ""}
        self.assertEqual(parse_decision(empty, []), empty)

    def test_each_fixed_anchor_has_distinct_targets_and_hard_negatives(self):
        cases = load_cases()
        all_ids = [record["id"] for case in cases for record in (case["anchor"], *case["archive"])]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        for case in cases:
            with self.subTest(case=case["id"]):
                labels = case["expected"]
                self.assertEqual(set(labels), {"transfer", "same_topic", "failed"})
                self.assertTrue(all(labels.values()))
                expected = [key for keys in labels.values() for key in keys]
                self.assertEqual(len(expected), len(set(expected)))
                self.assertLessEqual(set(expected), {record["id"] for record in case["archive"]})
