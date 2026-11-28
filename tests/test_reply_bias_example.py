"""Offline tests for the synthetic reply-style feedback example."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.reply_bias import (
    MAX_AGE_MINUTES,
    ReplyPlan,
    build_trials,
    feedback_bias,
    load_cases,
    model_messages,
    plan_reply,
    select_followup,
)
from memory_framework import MemoryStore, Scope


class ReplyBiasExampleTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "replies.sqlite3")
        self.scope = Scope("synthetic", "style-guide", "mira", "test")
        self.now = datetime(2020, 6, 1, 14, 0, tzinfo=timezone.utc)

    def record(self, event_id, bias, *, age=5, actor="user", kind="feedback", scope=None):
        self.store.record_event(
            scope or self.scope, event_id=event_id, kind=kind, text="一次合成对话中的独立反馈。",
            occurred_at=(self.now - timedelta(minutes=age)).isoformat(),
            metadata={"actor": actor, "reply_bias": bias},
        )

    def test_matched_fixture_trials_show_directional_changes_that_decay_over_time(self):
        cases = load_cases()
        by_scene_seed = defaultdict(dict)
        for row in build_trials(self.store, cases):
            key = (row["case"]["id"], row["seed"])
            self.assertNotIn(row["condition"], by_scene_seed[key])
            by_scene_seed[key][row["condition"]] = row

        mode_keys = {"detail": "detail_mode", "follow_up": "followup_mode"}
        other_axis = {"detail": "follow_up", "follow_up": "detail"}
        values = {"brief": 0, "expanded": 1, "omit": 0, "ask": 1}
        changes = Counter()
        self.assertEqual({scene_id for scene_id, _ in by_scene_seed}, {case["id"] for case in cases})
        for (scene_id, seed), group in by_scene_seed.items():
            with self.subTest(scene=scene_id, seed=seed):
                self.assertEqual(set(group), {"removed", "recent", "older"})
                baseline = group["removed"]
                case = baseline["case"]
                self.assertTrue(all(row["case"]["current"] == case["current"] for row in group.values()))
                axis = case["dimension"]
                for row in group.values():
                    self.assertEqual(getattr(row["plan"], other_axis[axis]),
                                     getattr(baseline["plan"], other_axis[axis]))
                if mode_keys[axis] in case:
                    continue
                initial = values[getattr(baseline["plan"], axis)]
                older = (values[getattr(group["older"]["plan"], axis)] - initial) * case["direction"]
                recent = (values[getattr(group["recent"]["plan"], axis)] - initial) * case["direction"]
                self.assertGreaterEqual(older, 0)
                self.assertGreaterEqual(recent, older)
                changes[axis, "older"] += older
                changes[axis, "recent"] += recent

        for axis in mode_keys:
            with self.subTest(axis=axis):
                self.assertGreater(changes[axis, "older"], 0)
                self.assertGreater(changes[axis, "recent"], changes[axis, "older"])

    def test_single_axis_feedback_moves_only_its_target_with_both_choices_unlocked(self):
        self.record("more-detail", {"detail": 1})
        self.record("fewer-questions", {"follow_up": -1})
        changed_detail = 0
        changed_questions = 0
        for seed in range(64):
            turn = {"current_at": self.now, "seed": seed, "scene_id": "unlocked-new-topic"}
            baseline = plan_reply(self.store, self.scope, **turn)
            more_detail = plan_reply(self.store, self.scope, feedback_id="more-detail", **turn)
            fewer_questions = plan_reply(self.store, self.scope, feedback_id="fewer-questions", **turn)
            self.assertEqual(more_detail.follow_up, baseline.follow_up)
            self.assertEqual(fewer_questions.detail, baseline.detail)
            if more_detail.detail != baseline.detail:
                self.assertEqual((baseline.detail, more_detail.detail), ("brief", "expanded"))
                changed_detail += 1
            if fewer_questions.follow_up != baseline.follow_up:
                self.assertEqual((baseline.follow_up, fewer_questions.follow_up), ("ask", "omit"))
                changed_questions += 1
        self.assertGreater(changed_detail, 0)
        self.assertGreater(changed_questions, 0)

    def test_explicit_modes_and_required_clarification_override_feedback(self):
        controls = [case for case in load_cases() if "detail_mode" in case and "followup_mode" in case]
        self.assertEqual(len(controls), 4)
        observed = set()
        for row in build_trials(self.store, controls, seeds=range(486, 494)):
            case, plan = row["case"], row["plan"]
            with self.subTest(scene=case["id"], condition=row["condition"], seed=row["seed"]):
                self.assertEqual(plan.detail, case["detail_mode"])
                self.assertEqual(plan.follow_up, case["followup_mode"])
                observed.add((plan.detail, plan.follow_up))
                if plan.follow_up == "required":
                    messages = model_messages(case["current"], plan)
                    self.assertIn("必要的澄清问题", messages[0]["content"])
                    self.assertIn("点出候选", messages[0]["content"])
                    self.assertIn("不要替用户决定", messages[0]["content"])
        self.assertEqual(observed, {("brief", "omit"), ("expanded", "omit"), ("brief", "required")})

    def test_feedback_bias_ignores_unavailable_ineligible_and_expired_events(self):
        other_scope = Scope("synthetic", "style-guide", "another-user", "test")
        known_bias = {"detail": 1, "follow_up": -1}
        self.record("other-user", known_bias, scope=other_scope)
        self.record("future", known_bias, age=-1)
        self.record("expired", known_bias, age=MAX_AGE_MINUTES)
        self.record("assistant", known_bias, actor="assistant")
        self.record("not-feedback", known_bias, kind="user_message")
        self.record("bad-directions", {"detail": 2, "follow_up": True})
        self.record("bad-types", {"detail": "1", "follow_up": -1.0})
        self.record("bad-annotation", [1, -1])
        self.record("valid", known_bias)

        neutral = {"detail": 0.0, "follow_up": 0.0}
        for event_id in (None, "missing", "other-user", "future", "expired", "assistant",
                         "not-feedback", "bad-directions", "bad-types", "bad-annotation"):
            with self.subTest(event_id=event_id):
                self.assertEqual(feedback_bias(self.store, self.scope, event_id, self.now), neutral)
        valid = feedback_bias(self.store, self.scope, "valid", self.now)
        self.assertGreater(valid["detail"], 0)
        self.assertLess(valid["follow_up"], 0)

    def test_messages_include_current_content_and_only_plan_level_style_guidance(self):
        cases = load_cases()
        feedback_texts = {case["feedback"] for case in cases}
        style_text = {}
        for row in build_trials(self.store, cases, seeds=(486, 487)):
            case = row["case"]
            plan = row["plan"]
            messages = model_messages(case["current"], plan)
            with self.subTest(scene=case["id"], condition=row["condition"], seed=row["seed"]):
                self.assertEqual([message["role"] for message in messages], ["system", "user"])
                self.assertEqual(messages[-1]["content"], case["current"])
                for message in messages:
                    self.assertFalse(any(feedback in message["content"] for feedback in feedback_texts))
                system_text = messages[0]["content"]
                self.assertEqual(system_text, style_text.setdefault(plan, system_text))

    def test_a_shared_draft_keeps_the_body_identical_when_only_the_followup_changes(self):
        current = "我刚把试印的纸贴到桌上，看着挺喜欢。"
        with_question, without_question = ReplyPlan("brief", "ask"), ReplyPlan("brief", "omit")
        self.assertEqual(model_messages(current, with_question, draft_optional=True),
                         model_messages(current, without_question, draft_optional=True))
        draft = {"answer": "贴出来就更能看出效果。", "follow_up": "你最喜欢哪处细节？"}
        self.assertEqual(select_followup(draft, "ask"), draft)
        self.assertEqual(select_followup(draft, "omit"), {"answer": draft["answer"], "follow_up": ""})
        self.assertEqual(select_followup(draft, "required"), draft)

    def test_required_words_must_be_in_the_field_that_answers_the_turn(self):
        terms = ("竹铃墙",)
        draft = {"answer": "挂牌组先记好编号。", "follow_up": "竹铃墙的分工还要再细化吗？"}
        for mode in ("ask", "omit"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "answer.*竹铃墙"):
                select_followup(draft, mode, required=terms)
        corrected = {**draft, "answer": "竹铃墙的挂牌组先记好编号。"}
        self.assertEqual(select_followup(corrected, "omit", required=terms),
                         {"answer": corrected["answer"], "follow_up": ""})
        clarification = {"answer": "", "follow_up": "需要安排竹铃墙还是纸灯墙？"}
        self.assertEqual(select_followup(clarification, "required", required=terms), clarification)
        with self.assertRaisesRegex(ValueError, "follow_up.*竹铃墙"):
            select_followup({"answer": "竹铃墙", "follow_up": "你指的是哪面墙？"}, "required", required=terms)


if __name__ == "__main__":
    unittest.main()
