import json
import unittest
from unittest.mock import AsyncMock

from memory_framework.reply_actions import check_reply_actions, parse_action_review, review_reply_actions


class ReplyActionTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_cited_originals_reach_review_and_final_wording_is_rechecked(self):
        quote = "排舞时只用半速练。正式伴奏一放，两个人又挤在一起。"
        original = ("双人跳跃只练了半速。", ["rehearsal"])
        revised = ("排舞时只用了半速。", ["rehearsal"])
        review = {"source_id": "rehearsal", "reply_sentence": 1, "source_sentence": 1, "claim": "双人跳跃",
                  "source_action": "排舞时只用半速练", "verdict": "unproven"}
        checked = []

        async def assess(messages, parse):
            data = json.loads(messages[1]["content"])
            self.assertEqual("".join(data["sources"]["rehearsal"].values()), quote)
            self.assertEqual(list(data["sources"]), ["rehearsal"])
            checked.append("".join(data["reply"].values()))
            return parse({"actions": [review] if len(checked) == 1 else []})

        revise = AsyncMock(return_value=revised)
        self.assertEqual(await check_reply_actions(original, {"rehearsal": quote, "other": "与此无关"},
                                                   "有过相似的练法吗？", None, assess, revise), revised)
        self.assertEqual(checked, [original[0], revised[0]])
        revise.assert_awaited_once_with(original, [
            {"source_id": "rehearsal", "wording": original[0], "claim": "双人跳跃", "evidence": "排舞时只用半速练。"}])

    async def test_still_ungrounded_rewrite_cannot_be_delivered(self):
        bad = ("谁来跳跃", ["one"])
        item = {"source_id": "one", "wording": "跳跃", "evidence": "排舞"}
        revise = AsyncMock(return_value=bad)
        with self.assertRaisesRegex(ValueError, "still attributes"):
            await check_reply_actions(bad, {"one": "排舞"}, "", None, AsyncMock(return_value=[item]), revise)
        revise.assert_awaited_once()

    def test_review_issues_require_literal_spans_bound_to_the_named_source(self):
        valid = {"source_id": "one", "reply_sentence": 1, "claim": "空翻", "source_sentence": 1,
                 "source_action": "排舞", "verdict": "unproven"}
        for changes in ({"source_id": "other"}, {"reply_sentence": 2}, {"source_sentence": 2}, {"claim": ""}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_action_review({"actions": [{**valid, **changes}]}, "他说要空翻。", {"one": "排舞练配合。"})

    def test_a_retranslated_action_cannot_replace_the_actual_japanese_wording(self):
        translated = "交递了红色绳子"
        claim = {"source_id": "one", "reply_sentence": 1, "source_sentence": 1, "claim": translated,
                 "source_action": translated, "verdict": "supported"}
        with self.assertRaisesRegex(ValueError, "copied verbatim"):
            parse_action_review({"actions": [claim]}, "赤い布を渡した。", {"one": translated})

    async def test_translated_item_is_glossed_blind_then_compared_with_cited_source(self):
        reply, source = "赤い布を渡した。", "对方接过一根红绳。"
        seen = []
        async def assess(messages, parse):
            item = json.loads(messages[1]["content"])
            seen.append(item)
            if "sources" not in item:
                self.assertNotIn(source, str(messages))
                return parse({"claims": [{"phrase": "赤い布", "meaning": "红布"}]})
            self.assertEqual(item["glosses"], {"赤い布": "红布"})
            return parse({"actions": [{"source_id": "one", "reply_sentence": 1, "source_sentence": 1, "claim": "赤い布",
                                       "source_action": "原文为红绳，译文用了布", "verdict": "unproven"}]})
        issues = await review_reply_actions(reply, {"one": source}, "发生什么了？", None, assess, translated=True)
        self.assertEqual(len(seen), 2)
        self.assertEqual((issues[0]["claim"], issues[0]["evidence"]), ("赤い布", source))
        with self.assertRaisesRegex(ValueError, "missing glossary phrase"):
            parse_action_review({"actions": []}, reply, {"one": source}, glosses={"赤い布": "红布"})
