import json
import unittest

from examples.candidate_routing import WEIGHT_OPTIONS, parse_weight, weight_messages
from examples.hybrid_retrieval import weighted_fusion
from memory_framework.hybrid_rank import review_ballot


class CandidateRoutingTest(unittest.TestCase):
    def setUp(self):
        self.lexical = [
            {"id": "failure", "text": "半速练习后，原速仍失败。", "score": 999, "expected": "failed"},
            {"id": "topic", "text": "把练习建议写在页脚。", "score": 100},
        ]
        self.semantic = [
            {"id": "success", "text": "单练衔接，接上前后动作后恢复原速，交接成功。", "similarity": 0.9},
            self.lexical[0],
        ]
        self.plan = {"intent": "transfer", "literal_query": "练习", "semantic_query": "练习衔接方法", "expected": "secret"}

    def test_prompt_has_originals_and_exact_frozen_weight_options(self):
        data = json.loads(weight_messages("找相通做法", "练琴", self.plan, self.lexical, self.semantic)[1]["content"])
        self.assertEqual(data["routes"], {"lexical": ["failure", "topic"], "semantic": ["success", "failure"]})
        self.assertEqual({row["id"] for row in data["candidates"]}, {"failure", "topic", "success"})
        self.assertTrue(all(set(row) == {"id", "text"} for row in data["candidates"]))
        self.assertEqual(set(data["plan"]), {"intent", "literal_query", "semantic_query"})
        self.assertEqual([row["lexical_weight"] for row in data["weight_options"]], list(WEIGHT_OPTIONS))
        for row in data["weight_options"]:
            self.assertEqual(row["top_ids"], [entry["id"] for entry in weighted_fusion(
                self.lexical, self.semantic, row["lexical_weight"], limit=3)])
        for key in ("success","failure","topic"):
            self.assertEqual(data["keep_at"][key], [row["lexical_weight"] for row in data["weight_options"]
                                                    if key in row["top_ids"]])

    def test_repair_sees_both_excessive_length_and_unreachable_first_choice(self):
        result = {"lexical_weight": 1, "reason": "长" * 181, "evidence": [
            {"id": "success", "role": "usable", "quote": "交接成功"}]}
        with self.assertRaises(ValueError) as error:
            parse_weight(result, self.lexical, self.semantic)
        self.assertIn("180", str(error.exception))
        self.assertIn("success", str(error.exception))
        self.assertIn("0.0", str(error.exception))
        with self.assertRaisesRegex(ValueError, "180"):
            parse_weight({**result, "lexical_weight": 0}, self.lexical, self.semantic)

    def test_numbered_review_restores_sources_and_keeps_original_tie_breaks(self):
        lexical = [{"id": "z", "text": "最后才发现错了。"}]
        semantic = [{"id": "a", "text": "先试过，找到了问题。"}]
        messages, parse = review_ballot("怎么做", "试验", self.plan, lexical, semantic)
        data = json.loads(messages[1]["content"])
        option = next(row for row in data["weight_options"] if row["lexical_weight"] == 0.5)
        self.assertEqual(option["top_ids"], [2, 1])
        obj = {"usable": [2], "counterexample": [1], "lexical_weight": 0.5, "reason": "成功记录排第一"}
        self.assertEqual(parse(obj)["evidence"], [
            {"id": "a", "quote": semantic[0]["text"], "role": "usable"},
            {"id": "z", "quote": lexical[0]["text"], "role": "counterexample"}])
        for invalid in ([0], [-1], [True], ["2"], [3], [2,2], [1], [1.0], None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse({**obj, "usable": invalid})
        with self.assertRaisesRegex(ValueError, "first usable"):
            parse({**obj, "lexical_weight": 1})

    def test_weight_requires_verbatim_distinct_candidate_evidence(self):
        obj = {"lexical_weight": 0.1, "evidence": [
            {"id": "success", "quote": "恢复原速，交接成功", "role": "usable"},
            {"id": "failure", "quote": "原速仍失败", "role": "counterexample"},
        ], "reason": "保留有成功结果支持的交接练习。"}
        self.assertEqual(parse_weight(obj, self.lexical, self.semantic), obj)
        for replacement in ({"id": "missing"}, {"quote": "完全没有失败"}, {"role": "certain"}):
            changed = {**obj, "evidence": [{**obj["evidence"][0], **replacement}]}
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                parse_weight(changed, self.lexical, self.semantic)
        with self.assertRaises(ValueError):
            parse_weight({**obj, "evidence": [obj["evidence"][0]] * 2}, self.lexical, self.semantic)

    def test_extreme_weights_empty_evidence_and_invalid_values(self):
        obj = {"lexical_weight": 0, "evidence": [], "reason": "候选均无法支持所问。"}
        self.assertEqual(parse_weight(obj, [], [])["lexical_weight"], 0.0)
        self.assertEqual(parse_weight({**obj, "lexical_weight": 1}, [], [])["lexical_weight"], 1.0)
        for weight in (True, -0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                parse_weight({**obj, "lexical_weight": weight}, self.lexical, self.semantic)
        with self.assertRaises(ValueError):
            weight_messages("问题", "上下文", self.plan, self.lexical,
                            [{"id": "failure", "text": "变更后的来源"}])

    def test_weight_must_actually_keep_the_model_primary_evidence_when_feasible(self):
        obj = {"lexical_weight": 1, "evidence": [
            {"id": "success", "quote": "交接成功", "role": "usable"},
        ], "reason": "保留成功记录"}
        with self.assertRaises(ValueError):
            parse_weight(obj, self.lexical, self.semantic)
        self.assertEqual(parse_weight({**obj, "lexical_weight": 0}, self.lexical, self.semantic)["lexical_weight"], 0)
        unreachable = [{"id": f"above-{i}", "text": f"记录{i}"} for i in range(3)] + self.semantic
        self.assertEqual(parse_weight(obj, self.lexical, unreachable), obj)
