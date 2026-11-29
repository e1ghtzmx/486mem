import json
import unittest

from examples.hybrid_handshake import (
    judge_messages, load_questions, parse_judgment, parse_plan, plan_messages,
)
from examples.relation_vectors import load_cases


class HybridHandshakeTest(unittest.TestCase):
    def test_plan_sees_only_input_and_weights_are_valid(self):
        messages = plan_messages("找那段原话", "之前聊过整理物品")
        self.assertEqual(json.loads(messages[1]["content"]),
                         {"question": "找那段原话", "context": "之前聊过整理物品"})
        plan = {"literal_query": "物品", "semantic_query": "整理物品的方法", "lexical_weight": 0.7, "reason": "定位旧事"}
        self.assertEqual(parse_plan(plan, "", "")["lexical_weight"], 0.7)
        for value in (True, -0.1, 1.1, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_plan({**plan, "lexical_weight": value}, "", "")

    def test_recall_and_transfer_share_sources_but_have_different_criteria(self):
        candidates = [{"id": "a", "text": "半速没问题，恢复原速仍失败。", "score": 9}]
        data = json.loads(judge_messages("查原话", "练习", "recall", candidates)[1]["content"])
        self.assertEqual(data["candidates"], [{"id": "a", "text": candidates[0]["text"]}])
        result = {"selected_id": None, "quote": "", "counterexample_id": "a", "counterexample_quote": "恢复原速仍失败"}
        self.assertEqual(parse_judgment(result, candidates, "transfer"), result)
        with self.assertRaises(ValueError):
            parse_judgment(result, candidates, "recall")
        with self.assertRaises(ValueError):
            parse_judgment({**result, "counterexample_quote": "已经成功"}, candidates, "transfer")

    def test_six_question_pairs_use_unchanged_archive(self):
        cases = load_cases()
        questions = load_questions()
        self.assertEqual({row["case_id"] for row in questions}, {case["id"] for case in cases})
        self.assertEqual(len(questions), 6)
        archive_ids = {row["id"] for case in cases for row in case["archive"]}
        self.assertEqual(len(archive_ids), 48)
        self.assertTrue(all(case["anchor"]["id"] not in archive_ids for case in cases))
        for row in questions:
            self.assertEqual(set(row), {"case_id", "recall", "transfer"})
            self.assertTrue(row["recall"] and row["transfer"])
