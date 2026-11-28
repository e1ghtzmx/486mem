"""Selection of program-provided source excerpts for proactive turns."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryBridge, MemoryStore, Scope


class ExperienceReferenceTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "references.sqlite3")
        self.scope = Scope("studio", "guide", "mira", "private")
        self.bridge = MemoryBridge(self.store)

    def record(self, event_id, text, time, *, scope=None, kind="user_message", metadata=None):
        self.store.record_event(
            scope or self.scope, event_id=event_id, kind=kind,
            occurred_at=f"2020-06-01T{time}:00+00:00", text=text, metadata=metadata,
        )

    def opportunity(self, event_id="chance", metadata=None, *, at="14:00", scope=None):
        if metadata is None:
            metadata = {"allowed": True, "expires_at": "2020-06-01T15:00:00+00:00"}
        self.record(event_id, "", at, scope=scope, kind="opportunity", metadata=metadata)

    @staticmethod
    def speech(source, ref):
        return {
            "action": "speak", "reply": "我想到一个适合我们上次练习的新点子。",
            "topic": "上次的练习", "reason": "接上已经讨论过的具体细节",
            "evidence_ids": [source], "experience_ref": ref,
        }

    def get_recent(self, context, event_id):
        return next(row for row in context["recent_events"] if row["event_id"] == event_id)

    def test_selected_excerpt_is_hydrated_and_reference_does_not_escape_runtime_result(self):
        self.record("source", "上次我们用胶片记录了打拍子那一段。", "12:00")
        self.opportunity()
        chosen = {}

        def model(context, _exchanges):
            selected = self.get_recent(context, "source")["quote_options"][0]
            chosen.update(selected)
            return {"decision": self.speech("source", selected["ref"])}

        now = "2020-06-01T14:10:00+00:00"
        result = self.bridge.run_turn(self.scope, "chance", model, now=now)
        self.assertEqual(result["experience_quote"], chosen["text"])
        self.assertNotIn("experience_ref", result)
        self.assertEqual(result["evidence_ids"], ["source"])

        context = self.bridge.open_turn(self.scope, "chance")
        proposed = self.speech("source", chosen["ref"])
        direct = self.bridge.validate_decision(self.scope, "chance", proposed, now=now, context=context)
        self.assertEqual(direct, result)
        with self.assertRaises(ValueError):
            self.bridge.validate_decision(self.scope, "chance", proposed, now=now)
        with self.assertRaises(ValueError):
            self.bridge.validate_decision(self.scope, "chance", {
                **proposed, "experience_quote": chosen["text"],
            }, now=now, context=context)

    def test_identical_text_cannot_make_an_unlisted_events_reference_valid(self):
        shared_text = "上次我们把木箱也当成了节拍器。"
        self.record("first", shared_text, "12:00")
        self.record("second", shared_text, "12:20")
        self.opportunity()
        context = self.bridge.open_turn(self.scope, "chance")
        first_options = self.get_recent(context, "first")["quote_options"]
        second_options = self.get_recent(context, "second")["quote_options"]
        self.assertEqual([option["text"] for option in first_options], [option["text"] for option in second_options])
        self.assertTrue({item["ref"] for item in first_options}.isdisjoint(item["ref"] for item in second_options))
        now = "2020-06-01T14:10:00+00:00"
        invalid = self.speech("second", first_options[0]["ref"])
        with self.assertRaises(ValueError):
            self.bridge.validate_decision(self.scope, "chance", invalid, now=now, context=context)

        accepted = self.bridge.run_turn(
            self.scope, "chance", lambda _context, _exchanges: {"decision": self.speech("second", second_options[0]["ref"])},
            now=now, include_attribution=True,
        )
        self.assertEqual(accepted["decision"]["experience_quote"], second_options[0]["text"])
        self.assertTrue({"first", "second"}.issubset(accepted["attribution"]["seen_evidence_ids"]))
        self.assertEqual(accepted["attribution"]["used_evidence_ids"], ["second"])

    def test_reference_cannot_be_replayed_for_matching_events_in_another_scope_or_opportunity(self):
        another_scope = Scope("studio", "guide", "kai", "private")
        source_text = "上次我们在练习曲的第一拍加入了木箱声。"
        for scope in (self.scope, another_scope):
            self.record("source", source_text, "12:00", scope=scope)
            self.opportunity(scope=scope)
        self.assertEqual(self.store.get_event(self.scope, "source"), self.store.get_event(another_scope, "source"))
        self.assertEqual(self.store.get_event(self.scope, "chance"), self.store.get_event(another_scope, "chance"))
        self.opportunity("second-chance")

        original_context = self.bridge.open_turn(self.scope, "chance")
        original = self.get_recent(original_context, "source")["quote_options"][0]
        copied_speech = self.speech("source", original["ref"])
        now = "2020-06-01T14:10:00+00:00"
        with self.assertRaises(ValueError):
            self.bridge.validate_decision(
                another_scope, "chance", copied_speech, now=now, context=original_context,
            )
        for scope, event_id in ((another_scope, "chance"), (self.scope, "second-chance")):
            with self.subTest(scope=scope, event_id=event_id):
                actual_context = self.bridge.open_turn(scope, event_id)
                actual = self.get_recent(actual_context, "source")["quote_options"][0]
                self.assertEqual(actual["text"], original["text"])
                self.assertNotEqual(actual["ref"], original["ref"])
                with self.assertRaises(ValueError):
                    self.bridge.validate_decision(scope, event_id, copied_speech, now=now, context=actual_context)
                accepted = self.bridge.validate_decision(
                    scope, event_id, self.speech("source", actual["ref"]), now=now, context=actual_context,
                )
                self.assertEqual(accepted["experience_quote"], original["text"])

    def test_full_source_reference_is_invalid_until_its_excerpt_is_presented(self):
        opening = "我们一起拆开过几十个原声片段，按照演奏的顺序逐一整理放在这一段中"
        source_text = opening * 24 + "。后来约定保留楼上练习时听到的最后一次回声。"
        self.record("long", source_text, "12:00")
        self.opportunity()
        binding = {"name": "memory_read_evidence", "arguments": {"ids": ["long"]}}
        now = "2020-06-01T14:10:00+00:00"
        context = self.bridge.open_turn(self.scope, "chance")
        preview = self.get_recent(context, "long")
        self.assertTrue(preview["text_truncated"])
        full = self.bridge.call_tool(self.scope, "chance", binding["name"], binding["arguments"])[0]
        option = next(item for item in full["quote_options"] if item["text"] not in preview["text"])
        speech = self.speech("long", option["ref"])
        self.assertNotIn(option["ref"], {item["ref"] for item in preview["quote_options"]})

        with self.assertRaises(ValueError):
            self.bridge.run_turn(
                self.scope, "chance", lambda _context, _exchanges: {"decision": speech}, now=now,
            )

        def reads_source(_context, exchanges):
            if not exchanges:
                return {"tool_calls": [binding]}
            self.assertIn(option, exchanges[0]["tool_results"][0]["result"][0]["quote_options"])
            return {"decision": speech}

        result = self.bridge.run_turn(self.scope, "chance", reads_source, now=now)
        self.assertEqual(result["experience_quote"], option["text"])

    def test_old_experience_hint_requires_timing_but_needs_no_extra_tool_round(self):
        self.record("old", "上次我们试了用旧唱片校准拍子。", "11:00")
        for index in range(8):
            self.record(f"later-{index}", "当前时段可以开口。", f"13:{index:02d}",
                        metadata={"evidence_role": "policy"})
        self.opportunity()
        selected = {}

        def model(context, _exchanges):
            recent = {row["event_id"] for row in context["recent_events"]}
            self.assertNotIn("old", recent)
            hint = next(item for item in context["experience_hints"] if item["event_id"] == "old")
            selected.update(hint["quote_options"][0])
            self.assertIn(selected["text"], hint["text_excerpt"])
            decision = self.speech(hint["event_id"], selected["ref"])
            if "timing" in recent:
                decision["evidence_ids"].append("timing")
            return {"decision": decision}

        with self.assertRaisesRegex(ValueError, "needs recent timing evidence"):
            self.bridge.run_turn(self.scope, "chance", model, now="2020-06-01T14:10:00+00:00", max_tool_rounds=0)
        self.record("timing", "刚刚找回了上次校准拍子用的旧唱片。", "14:15", metadata={"topic_anchor_id": "old"})
        self.opportunity("with-timing", at="14:20")
        accepted = self.bridge.run_turn(
            self.scope, "with-timing", model, now="2020-06-01T14:25:00+00:00", max_tool_rounds=0,
            include_attribution=True,
        )
        self.assertEqual(accepted["decision"]["experience_quote"], selected["text"])
        self.assertEqual(accepted["attribution"]["used_evidence_ids"], ["old", "timing"])

    def test_selected_experience_is_canonicalized_before_a_listed_timing_cue(self):
        self.record("old", "那时我们在木地板上试过交替的节拍。", "11:00")
        for index in range(8):
            self.record(f"policy-{index}", "这个时段允许开口。", f"13:{index:02d}",
                        metadata={"evidence_role": "policy"})
        self.record("timing", "刚才又听见了木地板上那段节拍。", "13:20",
                    metadata={"topic_anchor_id": "old"})
        self.opportunity()
        choice = {}

        def model(context, _exchanges):
            hint = next(row for row in context["experience_hints"] if row["event_id"] == "old")
            choice.update(hint["quote_options"][0])
            decision = self.speech("old", choice["ref"])
            decision["evidence_ids"] = ["timing", "old"]
            return {"decision": decision}

        accepted = self.bridge.run_turn(
            self.scope, "chance", model, now="2020-06-01T14:10:00+00:00", max_tool_rounds=0,
            include_attribution=True,
        )
        self.assertEqual(accepted["decision"]["evidence_ids"], ["old", "timing"])
        self.assertEqual(accepted["decision"]["experience_quote"], choice["text"])
        self.assertNotIn("experience_ref", accepted["decision"])
        self.assertEqual(accepted["attribution"]["used_evidence_ids"], ["old", "timing"])

    def test_issued_reference_still_obeys_opportunity_and_current_progress_gates(self):
        self.record("source", "上次我们用胶片记录了打拍子那一段。", "12:00")
        self.opportunity()
        self.opportunity("no-timing", metadata={"allowed": True})
        valid_time = "2020-06-01T14:05:00+00:00"

        def model(context, _exchanges):
            option = self.get_recent(context, "source")["quote_options"][0]
            return {"decision": self.speech("source", option["ref"])}

        for event_id, now in (
            ("no-timing", valid_time),
            ("chance", "2020-06-01T13:59:00+00:00"),
            ("chance", "2020-06-01T15:00:00+00:00"),
        ):
            with self.subTest(event_id=event_id, now=now), self.assertRaises(ValueError):
                self.bridge.run_turn(self.scope, event_id, model, now=now)
        self.assertEqual(self.bridge.run_turn(self.scope, "chance", model, now=valid_time)["action"], "speak")

        self.record("finished", "我们之前聊的练习已经完成了。", "14:07",
                    metadata={"topic_anchor_id": "source"})
        state = self.bridge.call_tool(self.scope, "finished", "memory_propose", {
            "proposal_id": "closed", "operation": "add", "kind": "progress", "subject": "source",
            "predicate": "conversation_progress", "value": {"state": "closed"}, "evidence_ids": ["finished"],
        })
        self.assertEqual(state["status"], "applied")
        with self.assertRaisesRegex(ValueError, "closed"):
            self.bridge.run_turn(self.scope, "chance", model, now="2020-06-01T14:08:00+00:00")


if __name__ == "__main__":
    unittest.main()
