import json
import unittest

from examples.candidate_rerank import parse_rerank, rerank_messages


class CandidateRerankTest(unittest.TestCase):
    def setUp(self):
        self.context = "练琴时先单练接点，再连前后段，恢复原速后通过。"
        self.question = "哪段别的话题里的旧事做法相通？"
        self.candidates = [
            {"id": "b", "text": "只练半速接点，原速仍失败。", "score": 90, "expected": "failed"},
            {"id": "a", "text": "单练交棒，再连前后段，恢复常速后成功。", "score": 10},
        ]
        self.selected = {
            "id": "a", "role": "usable", "shared_action": "单练接点再连接前后动作",
            "conditions": "都回到实际速度检验", "result": "恢复常速后成功",
            "quote": "单练交棒，再连前后段，恢复常速后成功",
            "anchor_span_ids": [1],
        }

    def test_prompt_uses_sorted_originals_without_ranks_or_gold(self):
        data = json.loads(rerank_messages(self.question, self.context, "transfer", self.candidates)[1]["content"])
        self.assertEqual(data["question"], self.question)
        self.assertEqual(data["context"], self.context)
        self.assertEqual(data["candidates"], [
            {"id": "a", "text": self.candidates[1]["text"]},
            {"id": "b", "text": self.candidates[0]["text"]},
        ])
        self.assertEqual(data["anchor_spans"], [{"id": 1, "text": self.context}])
        self.assertEqual(set(data), {"question", "context", "anchor_spans", "candidates"})

    def test_selections_bind_candidate_and_anchor_evidence(self):
        obj = {"selections": [self.selected]}
        result = parse_rerank(obj, self.question, self.context, "transfer", self.candidates)["selections"][0]
        expected = {key: value for key, value in self.selected.items() if key != "anchor_span_ids"}
        self.assertEqual(result, {**expected, "anchor_quote": self.context})
        for change in ({"id": "absent"}, {"quote": "交棒仍失败"}, {"anchor_span_ids": [0]},
                       {"anchor_span_ids": []}, {"anchor_span_ids": [True]},
                       {"role": "irrelevant"}, {"shared_action": " "},
                       {"conditions": "长" * 121}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_rerank({"selections": [{**self.selected, **change}]},
                             self.question, self.context, "transfer", self.candidates)

    def test_empty_uncertain_and_recall_roles(self):
        self.assertEqual(parse_rerank({"selections": []}, "", "", "transfer", []), {"selections": []})
        uncertain = {**self.selected, "role": "uncertain", "anchor_span_ids": [], "conditions": "条件未知"}
        self.assertEqual(parse_rerank({"selections": [uncertain]}, "", self.context, "transfer", self.candidates)
                         ["selections"][0]["anchor_quote"], "")
        recall = {**self.selected, "anchor_span_ids": []}
        self.assertEqual(parse_rerank({"selections": [recall]}, "", "", "recall", self.candidates)
                         ["selections"][0]["anchor_quote"], "")
        with self.assertRaises(ValueError):
            parse_rerank({"selections": [self.selected]}, "", self.context, "recall", self.candidates)
        with self.assertRaises(ValueError):
            parse_rerank({"selections": [uncertain]}, "", self.context, "recall", self.candidates)
        with self.assertRaises(ValueError):
            parse_rerank({"selections": []}, "", "", "unknown", [])

    def test_distinct_bounded_selections_and_consistent_union(self):
        for choices in ([self.selected] * 2, [self.selected] * 4):
            with self.subTest(count=len(choices)), self.assertRaises(ValueError):
                parse_rerank({"selections": choices}, "", self.context, "transfer", self.candidates)
        with self.assertRaises(ValueError):
            rerank_messages("", "", "transfer", self.candidates + [{"id": "a", "text": "另一段"}])
        with self.assertRaises(ValueError):
            rerank_messages("", "", "transfer",
                            [{"id": str(i), "text": "记录"} for i in range(17)])

    def test_anchor_spans_resolve_exact_original_and_reject_invalid_order(self):
        context = "先试。再核对！最后继续？"
        row = {**self.selected, "anchor_span_ids": [1, 2]}
        result = parse_rerank({"selections": [row]}, "", context, "transfer", self.candidates)
        self.assertEqual(result["selections"][0]["anchor_quote"], "先试。再核对！")
        self.assertIn(result["selections"][0]["anchor_quote"], context)
        for indices in ([2, 1], [1, 3], [1, 1], [4], [-1], "1"):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                parse_rerank({"selections": [{**row, "anchor_span_ids": indices}]},
                             "", context, "transfer", self.candidates)
