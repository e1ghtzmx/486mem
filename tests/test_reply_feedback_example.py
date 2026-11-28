"""Offline checks for model annotations before they affect reply planning."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.reply_bias import MAX_AGE_MINUTES, MAX_BIAS, build_trials, feedback_bias, load_cases, model_messages
from examples.reply_feedback import build_recognized_trials, feedback_messages, parse_feedback, port_legacy_case
from memory_framework import MemoryStore, Scope


class ReplyFeedbackExampleTests(unittest.TestCase):
    def setUp(self):
        self.utterance = "我一贯喜欢展开讲，不过今天赶时间，先别追问。"
        self.mixed = {
            "detail": {"kind": "lasting", "direction": 1, "evidence": "我一贯喜欢展开讲"},
            "follow_up": {"kind": "temporary", "direction": -1, "evidence": "今天赶时间，先别追问"},
        }
        self.raw_mixed = {"intent": "self_preference", **self.mixed}
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "experiment.sqlite3")

    def test_feedback_prompt_keeps_the_raw_utterance_and_only_prior_context(self):
        prior = {"prior_user": "能讲一下过程吗？", "prior_assistant": "要我再举个例子吗？"}
        system, payload = feedback_messages(self.utterance, **prior)
        self.assertEqual(system["role"], "system")
        self.assertEqual(payload["role"], "user")
        self.assertEqual(json.loads(payload["content"]), {**prior, "utterance": self.utterance})

    def test_rejects_nonverbatim_evidence_and_inconsistent_kind_direction(self):
        self.assertEqual(parse_feedback(self.raw_mixed, self.utterance), self.mixed)
        bad_fields = (
            {"evidence": "今天没空，所以少追问"}, {"evidence": ""},
            {"direction": True}, {"direction": 0}, {"kind": "permanent"},
            {"kind": "none", "direction": 0}, {"extra": True},
        )
        for fields in bad_fields:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                result = {**self.raw_mixed, "follow_up": {**self.raw_mixed["follow_up"], **fields}}
                parse_feedback(result, self.utterance)
        with self.assertRaises(ValueError):
            parse_feedback({"detail": self.raw_mixed["detail"]}, self.utterance)

    def test_model_intent_blocks_even_verbatim_signals_for_local_edits_or_quotes(self):
        neutral = {axis: {"kind": "none", "direction": 0, "evidence": ""} for axis in self.mixed}
        for intent in ("local_edit", "quoted_or_hypothetical", "other"):
            with self.subTest(intent=intent):
                self.assertEqual(parse_feedback({**self.raw_mixed, "intent": intent}, self.utterance), neutral)

    def test_adopting_quoted_advice_as_a_default_keeps_the_full_commitment(self):
        quote = "先给短答，有需要再补背景"
        adoption = "我自己也喜欢这样，以后都按这个来"
        follow_up = {"kind": "temporary", "direction": -1, "evidence": "今天也先少追问几句"}
        utterance = f"朋友说「{quote}」。{adoption}。{follow_up['evidence']}。"
        for kind, evidence in (("temporary", quote), ("lasting", adoption)):
            with self.subTest(evidence=evidence):
                raw = {
                    "intent": "self_preference",
                    "detail": {"kind": kind, "direction": -1, "evidence": evidence},
                    "follow_up": follow_up,
                }
                parsed = parse_feedback(raw, utterance)
                detail = parsed["detail"]
                self.assertEqual((detail["kind"], detail["direction"]), ("lasting", -1))
                self.assertIn(detail["evidence"], utterance)
                self.assertIn(quote, detail["evidence"])
                self.assertIn(adoption, detail["evidence"])
                self.assertEqual(parsed["follow_up"], follow_up)

    def test_quoting_advice_and_adopting_it_for_today_have_distinct_effects(self):
        quote = "以后给我答短一些，有需要再补细节"
        neutral = {"kind": "none", "direction": 0, "evidence": ""}
        proposed = {"kind": "temporary", "direction": -1, "evidence": quote}
        for ending, intent, expected_kind in (
            ("只是在复述他的话，先把原话写进纪要。", "quoted_or_hypothetical", "none"),
            ("我自己也喜欢这样，今天先按这个来。", "self_preference", "temporary"),
            ("我自己也喜欢这样，以后都按这个来，不过目前只限今天。", "self_preference", "temporary"),
        ):
            with self.subTest(ending=ending):
                utterance = f"同事说‘{quote}’。{ending}"
                result = parse_feedback({"intent": intent, "detail": proposed, "follow_up": neutral}, utterance)
                self.assertEqual(result["detail"]["kind"], expected_kind)
                self.assertEqual(result["follow_up"], neutral)

    def test_scoped_detail_and_question_evidence_cannot_leak_into_general_detail(self):
        question = "今天聊近况可以围绕做法问一句"
        follow_up = {"kind": "temporary", "direction": 1, "evidence": question}
        expected = {"detail": {"kind": "none", "direction": 0, "evidence": ""}, "follow_up": follow_up}
        topic_only = "以后只在写社团摄影教程时多讲镜头选择"
        detail_cases = (
            (topic_only, topic_only, "lasting"),
            (topic_only, "多讲镜头选择", "lasting"),
            (question, question, "temporary"),
        )
        for earlier, evidence, kind in detail_cases:
            with self.subTest(evidence=evidence):
                utterance = "。".join(dict.fromkeys((earlier, question)))
                raw = {
                    "intent": "self_preference",
                    "detail": {"kind": kind, "direction": 1, "evidence": evidence},
                    "follow_up": follow_up,
                }
                self.assertEqual(parse_feedback(raw, utterance), expected)

    def test_acknowledging_an_update_does_not_set_reply_length(self):
        acknowledgement = "今天我说近况时，先接一下就好。"
        follow_up = {"kind": "temporary", "direction": -1, "evidence": "也先少追问几句。"}
        for length_request in ("", "正文写短一些。"):
            with self.subTest(length_request=length_request):
                detail = {"kind": "temporary", "direction": -1, "evidence": acknowledgement + length_request}
                utterance = detail["evidence"] + follow_up["evidence"]
                raw = {"intent": "self_preference", "detail": detail, "follow_up": follow_up}
                actual = parse_feedback(raw, utterance)
                expected_detail = detail if length_request else {"kind": "none", "direction": 0, "evidence": ""}
                self.assertEqual(actual, {"detail": expected_detail, "follow_up": follow_up})

    def test_mixed_preferences_age_independently_and_are_scope_bound(self):
        scope = Scope("synthetic", "feedback", "user", "here")
        other_scope = Scope("synthetic", "feedback", "user", "elsewhere")
        occurred_at = datetime(2026, 6, 1, tzinfo=timezone.utc)
        self.store.record_event(
            scope, event_id="feedback", kind="feedback", text=self.utterance, occurred_at=occurred_at.isoformat(),
            metadata={"actor": "user", "reply_bias": parse_feedback(self.raw_mixed, self.utterance)},
        )
        near, far, expired = [feedback_bias(self.store, scope, "feedback", occurred_at + timedelta(minutes=minutes))
                              for minutes in (5, 70, MAX_AGE_MINUTES)]
        self.assertEqual([item["detail"] for item in (near, far, expired)], [MAX_BIAS] * 3)
        self.assertLess(near["follow_up"], far["follow_up"])
        self.assertLess(far["follow_up"], expired["follow_up"])
        self.assertEqual(expired["follow_up"], 0)
        for test_scope, at in ((other_scope, occurred_at), (scope, occurred_at - timedelta(seconds=1))):
            self.assertEqual(feedback_bias(self.store, test_scope, "feedback", at), {"detail": 0, "follow_up": 0})

    def test_legacy_plans_match_when_recognition_agrees_and_no_gold_is_used_without_annotation(self):
        originals = load_cases()
        cases = [port_legacy_case(case) for case in originals]
        gold = {case["id"]: {
            axis: {**mark, "evidence": case["feedback"] if mark["direction"] else ""}
            for axis, mark in case["expected"].items()
        } for case in cases}
        legacy = list(build_trials(self.store, originals))
        recognized = list(build_recognized_trials(self.store, cases, gold))
        self.assertEqual([row["plan"] for row in legacy], [row["plan"] for row in recognized])
        for row in recognized:
            case = row["case"]
            messages = model_messages(case["current"], row["plan"], required=case["required"])
            self.assertTrue(all(case["feedback"] not in message["content"] for message in messages))

        neutral = list(build_recognized_trials(self.store, cases, {}))
        baselines = {(row["case"]["id"], row["seed"]): row["plan"] for row in neutral
                     if row["condition"] == "removed"}
        for row in neutral:
            self.assertEqual(row["plan"], baselines[row["case"]["id"], row["seed"]])
