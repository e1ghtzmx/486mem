import json
import unittest

from memory_framework.experience_reference import (
    clarification, needs_reference_plan, parse_reference, pending_request, reference_messages,
)


class ExperienceReferenceTests(unittest.TestCase):
    def setUp(self):
        self.text = "我在剧场的盒子收纸条，也给入口牌印了一张小样。"
        self.history = [{"event_id": "old", "kind": "user_message", "text": self.text,
                         "occurred_at": "1900-01-01", "time_known": False}]
        self.first = {"event_id": "old", "label": "剧场", "quote": "我在剧场的盒子收纸条"}
        self.second = {"event_id": "old", "label": "入口牌", "quote": "也给入口牌印了一张小样"}

    def resolve(self, rows, label="", current=""):
        return parse_reference({"episodes": rows, "picked_label": label, "current_quote": current},
                               self.history, "这次")

    def test_open_or_resolved_episodes_in_the_same_message(self):
        open_cases = self.resolve([self.first, self.second])
        self.assertEqual(clarification(open_cases["references"], "zh"), "你指的是「剧场」还是「入口牌」？")
        self.assertEqual(self.resolve([self.first, self.second], "入口牌")["references"],
                         [{"event_id": "old", "quote": self.second["quote"]}])
        self.assertEqual(self.resolve([self.first])["status"], "selected")
        self.assertEqual(self.resolve([])["status"], "missing")

    def test_reject_invisible_ids_and_invented_or_misattributed_text(self):
        for row in ({**self.first, "event_id": "other-room"}, {**self.first, "label": "展台"},
                    {**self.first, "quote": "我在门口收纸条"}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.resolve([row])
        with self.assertRaises(ValueError):
            self.resolve([], current="这次")
        with self.assertRaises(ValueError):
            self.resolve([], current=self.text)

    def test_ordinal_uses_last_clarification_and_unknown_time_is_hidden(self):
        query = {"kind": "user_message", "text": "这次有类似经历吗？", "event_id": "ask"}
        clarifier = {"kind": "assistant_message", "text": "你指的是「入口牌」还是「剧场」？", "event_id": "clarify"}
        recent = [*self.history, query, clarifier]
        prompt = json.loads(reference_messages("第二个", recent)[1]["content"])
        self.assertNotIn("occurred_at", prompt["previous"][0])
        self.assertEqual(prompt["selected_label"], "剧场")
        self.assertEqual(pending_request(recent), query)
        self.assertIsNone(pending_request(recent[:-1]))
        self.assertTrue(needs_reference_plan("第二个", recent))
        self.assertFalse(needs_reference_plan("这回选的是甲。", self.history))
        self.assertFalse(needs_reference_plan("刚才那个先留着。用中文回答。", self.history))
