"""Recall combinations and evidence attribution through the model-facing bridge."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryBridge, MemoryStore, Scope


class AttributionAndRecallTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "memory.sqlite3")
        self.scope = Scope("orchard", "guide", "mina", "planning")
        self.bridge = MemoryBridge(self.store)

    def record(self, event_id, text, at, *, related_to=None, kind="user_message", metadata=None):
        return self.store.record_event(
            self.scope, event_id=event_id, kind=kind, occurred_at=at,
            text=text, related_to=related_to, metadata=metadata,
        )

    def remember_example(self, evidence_id, subject, value):
        return self.store.propose(self.scope, {
            "proposal_id": "add-" + evidence_id, "operation": "add", "kind": "fact",
            "subject": subject, "predicate": "经过", "value": value,
            "evidence_ids": [evidence_id],
        }, event_id=evidence_id, approved=True)

    def forget_example(self, saved, event_id):
        return self.store.propose(self.scope, {
            "proposal_id": "forget-" + event_id, "operation": "forget", "memory_id": saved["memory_id"],
            "base_version": saved["version"], "evidence_ids": [event_id],
        }, event_id=event_id, approved=True)

    def test_aliases_time_and_graph_anchor_reduce_similar_experience_candidates(self):
        self.record("notes", "我们聊过公开表达前可以怎么准备。", "2020-05-28T14:00:00+00:00")
        self.record("older", "以前第一次朗读时，只记住开场词就够了。", "2020-05-29T14:00:00+00:00",
                    related_to="notes")
        self.record("reading", "第一次朗读前有些紧张，练熟前三句很管用。", "2020-06-01T14:00:00+00:00",
                    related_to="notes")
        self.record("tour", "第一次讲解展品时，先找一位同伴演练了一遍。", "2020-06-03T14:00:00+00:00",
                    related_to="notes")
        self.record("lunch", "午餐有一份沙拉，晚上准备早点回家。", "2020-06-03T16:00:00+00:00",
                    related_to="notes")
        self.record("device", "主持区的设备预设改了，音量从二调到三。", "2020-06-04T14:00:00+00:00")
        self.record("later", "后来又做了一次讲解，直接用了简短提纲。", "2020-06-06T14:00:00+00:00",
                    related_to="notes")
        self.record("question", "明早第一次主持，怕临场卡住。", "2020-06-07T14:00:00+00:00")

        arguments = {
            "query": "主持", "aliases": ["朗读", "讲解"], "intent": "evidence", "anchor_ids": ["notes"],
            "since": "2020-06-01T14:00:00+00:00", "as_of": "2020-06-05T14:00:00+00:00", "linked_only": True,
        }
        rows = self.bridge.call_tool(self.scope, "question", "memory_recall", arguments)
        self.assertEqual({row["event_id"] for row in rows}, {"reading", "tour"})
        self.assertEqual(
            self.bridge.call_tool(self.scope, "question", "memory_recall",
                                  {**arguments, "anchor_ids": ["unavailable"]}),
            [],
        )

    def test_attribution_records_what_model_saw_and_only_what_it_cited(self):
        used = self.record("used", "第一次朗读时先练开场三句。", "2020-06-01T12:00:00+00:00")
        viewed = self.record("viewed", "第一次讲解是和同伴排练的。", "2020-06-01T12:01:00+00:00")
        used_memory = self.remember_example(used["event_id"], "朗读", "先练开场三句")
        viewed_memory = self.remember_example(viewed["event_id"], "讲解", "与同伴排练")
        self.record("question", "明早主持，有什么能提前准备的？", "2020-06-01T13:00:00+00:00")

        def model(_context, exchanges):
            if not exchanges:
                return {"tool_calls": [{
                    "name": "memory_read_evidence", "arguments": {"ids": ["used", "viewed"]},
                }]}
            return {"decision": {"action": "speak", "reply": "可以先练熟开场的三句话。",
                                 "evidence_ids": ["used"]}}

        result = self.bridge.run_turn(self.scope, "question", model, include_attribution=True)
        self.assertEqual(result["decision"]["evidence_ids"], ["used"])
        self.assertTrue({"used", "viewed"}.issubset(result["attribution"]["seen_evidence_ids"]))
        self.assertEqual(result["attribution"]["used_evidence_ids"], ["used"])
        self.record("answer", result["decision"]["reply"], "2020-06-01T13:01:00+00:00",
                    kind="assistant_message", related_to="question", metadata=result["attribution"])

        def neighbors(anchor):
            return {row["event_id"] for row in self.store.recall(
                self.scope, intent="evidence", anchor_ids=[anchor], linked_only=True,
            )}

        self.assertIn("answer", neighbors("used"))
        self.assertNotIn("answer", neighbors("viewed"))
        self.record("forget-viewed", "忘记与同伴排练的例子。", "2020-06-01T14:00:00+00:00")
        self.assertEqual(self.forget_example(viewed_memory, "forget-viewed")["status"], "applied")
        self.assertIsNotNone(self.store.get_event(self.scope, "answer"))
        self.record("forget-used", "忘记练习开场三句的例子。", "2020-06-01T15:00:00+00:00")
        self.assertEqual(self.forget_example(used_memory, "forget-used")["status"], "applied")
        self.assertIsNone(self.store.get_event(self.scope, "answer"))

    def test_candidate_pointer_without_presented_source_is_insufficient_to_cite(self):
        self.record("old-source", "那次排练是在北厅。", "2020-06-01T12:00:00+00:00")
        self.remember_example("old-source", "排练地点", "北厅")
        for index in range(8):
            self.record(f"other-{index}", "这是一条后来聊到的无关闲谈。", f"2020-06-01T13:{index:02d}:00+00:00")
        self.record("question", "排练地点在哪儿？", "2020-06-01T14:00:00+00:00")
        calls = [{"name": "memory_recall", "arguments": {"query": "排练地点"}}]
        decision = {"action": "speak", "reply": "当时是在北厅。", "evidence_ids": ["old-source"]}

        def only_sees_pointer(_context, exchanges):
            if not exchanges:
                return {"tool_calls": calls}
            row = exchanges[0]["tool_results"][0]["result"][0]
            self.assertEqual(row["evidence_ids"], ["old-source"])
            return {"decision": decision}

        for flag in (False, True):
            with self.subTest(report=flag), self.assertRaisesRegex(ValueError, "not presented as source text"):
                self.bridge.run_turn(self.scope, "question", only_sees_pointer, include_attribution=flag)

        def reads_source(_context, exchanges):
            if not exchanges:
                return {"tool_calls": calls}
            if len(exchanges) == 1:
                return {"tool_calls": [{
                    "name": "memory_read_evidence", "arguments": {"ids": ["old-source"]},
                }]}
            return {"decision": decision}

        confirmed = self.bridge.run_turn(self.scope, "question", reads_source, include_attribution=True)
        self.assertEqual(confirmed["attribution"]["used_evidence_ids"], ["old-source"])
        self.assertEqual(self.bridge.run_turn(self.scope, "question", reads_source), confirmed["decision"])

    def test_viewing_an_event_does_not_use_it_when_model_omits_evidence_ids(self):
        self.record("event", "我们前阵聊过开场自我介绍。", "2020-06-01T13:00:00+00:00")
        self.record("question", "你在吗？", "2020-06-01T14:00:00+00:00")

        def model(_context, _exchanges):
            return {"decision": {"action": "speak", "reply": "在呢。"}}

        result = self.bridge.run_turn(self.scope, "question", model, include_attribution=True)
        self.assertIn("event", result["attribution"]["seen_evidence_ids"])
        self.assertEqual(result["attribution"]["used_evidence_ids"], [])

    def test_proactive_quote_must_be_in_the_excerpt_or_a_full_source_read(self):
        quote = "找一位同伴演练"
        self.record("original", "这是我们关于主持的详细讨论。" * 45 + quote + "很有用。",
                    "2020-06-01T13:00:00+00:00", metadata={"evidence_role": "experience"})
        self.record("opportunity", "", "2020-06-02T14:00:00+00:00", kind="opportunity",
                    metadata={"allowed": True, "expires_at": "2020-06-02T15:00:00+00:00"})
        now = "2020-06-02T14:30:00+00:00"
        speech = {
            "action": "speak", "reply": "今天还可以试试和同伴排练一次。",
            "topic": "主持演练", "reason": "续上昨天的详细讨论",
            "evidence_ids": ["original"], "experience_quote": quote,
        }

        def guesses_quote(context, _exchanges):
            visible = next(row for row in context["recent_events"] if row["event_id"] == "original")
            self.assertTrue(visible["text_truncated"])
            self.assertNotIn(quote, visible["text"])
            return {"decision": speech}

        for flag in (False, True):
            with self.subTest(report=flag), self.assertRaisesRegex(ValueError, "not present in the text shown"):
                self.bridge.run_turn(self.scope, "opportunity", guesses_quote, now=now, include_attribution=flag)

        def reads_quote(_context, exchanges):
            if not exchanges:
                return {"tool_calls": [{
                    "name": "memory_read_evidence", "arguments": {"ids": ["original"]},
                }]}
            return {"decision": speech}

        confirmed = self.bridge.run_turn(self.scope, "opportunity", reads_quote, now=now, include_attribution=True)
        self.assertEqual(confirmed["decision"]["experience_quote"], quote)
        self.assertEqual(self.bridge.run_turn(self.scope, "opportunity", reads_quote, now=now), confirmed["decision"])

        # A host may render additional rows itself. Only excerpts it actually included
        # count, including for a reference selected from a host-rendered quote option.
        context = self.bridge.open_turn(self.scope, "opportunity")
        context["experience_hints"] = []
        context["recent_events"] = []
        def validate(decision, *rows):
            return self.bridge.validate_decision(
                self.scope, "opportunity", decision, now=now, context=context, extra_candidates=iter(rows),
            )
        with self.assertRaisesRegex(ValueError, "not presented as source text"):
            validate(speech, {"event_id": "original"})
        with self.assertRaisesRegex(ValueError, "not present in the text shown"):
            validate(speech, {"event_id": "original", "text_excerpt": "这是我们关于主持的详细讨论。"})
        self.assertEqual(validate(speech, {"event_id": "original", "text_excerpt": quote}), speech)
        full = self.bridge.call_tool(self.scope, "opportunity", "memory_read_evidence", {"ids": ["original"]})[0]
        option = full["quote_options"][-1]
        by_ref = dict(speech, experience_ref=option["ref"])
        del by_ref["experience_quote"]
        self.assertEqual(validate(by_ref, full)["experience_quote"], option["text"])


if __name__ == "__main__":
    unittest.main()
