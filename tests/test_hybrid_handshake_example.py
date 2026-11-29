import json
import unittest

from examples.hybrid_handshake import (
    judge_messages, load_questions, parse_judgment, parse_plan, plan_messages,
)
from examples.relation_vectors import load_cases


class HybridHandshakeTest(unittest.TestCase):
    def test_plan_sees_only_input_and_preserves_original_event_terms(self):
        messages = plan_messages("找那段原话", "之前聊过整理物品")
        self.assertEqual(json.loads(messages[1]["content"]),
                         {"question": "找那段原话", "context": "之前聊过整理物品"})
        question = "说到撤营分工，我记得书市关门交班时有人差点收走订书。把那段原话找出来。"
        context = "录旁白时设备坏了会打手势叫停。"
        plan = {"intent": "recall", "terms": ["书市关门交班", "订书"], "semantic_goal": "", "reason": "定位旧事"}
        parsed = parse_plan(plan, question, context)
        self.assertEqual(parsed["literal_query"], "书市关门交班 订书")
        self.assertEqual(parsed["semantic_query"], parsed["literal_query"])
        for bad in ({"terms": ["订书机"]}, {"terms": ["录旁白"]},
                    {"semantic_goal": "录旁白的人收走订书机"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_plan({**plan, **bad}, question, context)

    def test_transfer_can_generalize_supported_actions(self):
        plan = {"intent": "transfer", "terms": ["打手势叫停"], "semantic_goal": "紧急问题即时打断",
                "reason": "按做法匹配"}
        parsed = parse_plan(plan, "有其他旧事可借鉴吗", "设备坏了会打手势叫停。")
        self.assertEqual(parsed["semantic_query"], "紧急问题即时打断")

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
