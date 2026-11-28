"""Archived conversation cues for opportunities that supply no topic."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryBridge, MemoryStore, Scope


class InitiativeDiscoveryTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "initiative.sqlite3")
        self.scope = Scope("studio", "guide", "mira", "private")
        self.bridge = MemoryBridge(self.store)

    def record(self, event_id, text, time, *, scope=None, kind="user_message", metadata=None):
        self.store.record_event(
            scope or self.scope, event_id=event_id, kind=kind,
            occurred_at=f"2020-06-01T{time}:00+00:00", text=text, metadata=metadata,
        )

    def opportunity(self):
        self.record("chance", "", "14:00", kind="opportunity",
                    metadata={"allowed": True, "expires_at": "2020-06-01T17:00:00+00:00"})

    def recent_policy_fillers(self):
        for index in range(8):
            self.record(f"recent-{index}", "当前时段可以开启一次对话。", f"13:{index:02d}",
                        metadata={"evidence_role": "policy"})

    def progress(self, anchor, state, at, *, review_at=None, prior=None):
        event_id = f"state-{state}-{anchor}-{at}"
        self.record(event_id, f"我确认了这个话题的进度。{state}", at, metadata={"topic_anchor_id": anchor})
        value = {"state": state}
        if review_at is not None:
            value["review_at"] = review_at
        proposal = {
            "proposal_id": event_id, "value": value, "evidence_ids": [event_id],
        }
        if prior is None:
            proposal.update(operation="add", kind="progress", subject=anchor, predicate="conversation_progress")
        else:
            proposal.update(operation="revise", relation="supersession",
                            memory_id=prior["memory_id"], base_version=prior["version"])
        result = self.bridge.call_tool(self.scope, event_id, "memory_propose", proposal)
        self.assertEqual(result["status"], "applied")
        return result

    @staticmethod
    def speech(source, quote):
        return {
            "action": "speak", "reply": "我想到一个适合我们上次那段练习的变奏。",
            "topic": "之前一起试的练习", "reason": "可以在这个允许的时段分享一个新点子",
            "evidence_ids": [source], "experience_quote": quote,
        }

    @staticmethod
    def reads_then_speaks(speech):
        def model(_context, exchanges):
            if not exchanges:
                return {"tool_calls": [{
                    "name": "memory_read_evidence", "arguments": {"ids": speech["evidence_ids"]},
                }]}
            return {"decision": speech}
        return model

    def test_blank_opportunity_discovers_open_and_due_topics_beyond_recent_context(self):
        topics = (
            ("open", "unfinished", None),
            ("due", "awaiting_follow_up", "2020-06-01T14:00:00+00:00"),
            ("too-early", "awaiting_follow_up", "2020-06-01T14:01:00+00:00"),
            ("unagreed", "awaiting_follow_up", None),
            ("closed", "closed", None),
            ("reserved", "do_not_revisit", None),
        )
        for index, (anchor, state, review_at) in enumerate(topics):
            self.record(anchor, f"我们一起完成了一个练习。主题编号是 {anchor}。", f"10:{index:02d}")
            self.record("detail-" + anchor, "当时还有几个变奏可以继续比较。", f"11:{index:02d}",
                        metadata={"topic_anchor_id": anchor})
            self.progress(anchor, state, f"12:{index:02d}", review_at=review_at)
        self.record("old-policy", "助手可以在闲时搭话一次。", "12:30", metadata={"evidence_role": "policy"})
        self.record("other-user", "我们试过一套开场准备。", "12:45",
                    scope=Scope("studio", "guide", "kai", "private"))
        for index in range(6):
            self.record(f"spare-{index}", f"我们一起听了第 {index + 1} 段录音。", f"12:5{index}")
        self.recent_policy_fillers()
        self.opportunity()
        self.record("not-known-yet", "之后我们才一起写了新旋律。", "14:40")

        context = self.bridge.open_turn(self.scope, "chance")
        hints = context["experience_hints"]
        ids = {row["event_id"] for row in hints}
        self.assertEqual(len(hints), 4)
        self.assertEqual(len(hints), len(ids))
        self.assertTrue({"open", "due"}.issubset(ids))
        blocked = {"too-early", "unagreed", "closed", "reserved"}
        self.assertTrue(ids.isdisjoint(blocked | {"detail-" + anchor for anchor in blocked}))
        self.assertTrue(ids.isdisjoint({"old-policy", "other-user", "not-known-yet"}))
        self.assertTrue(ids.isdisjoint(row["event_id"] for row in context["recent_events"]))
        self.assertTrue(all("text" not in row and 0 < len(row["text_excerpt"]) <= 500 for row in hints))

    def test_blank_opportunity_can_recall_an_untracked_experience_and_still_skip(self):
        quote = "从琴弦上敲出双音"
        preview = "上回我们一起试了几种琴弦练习。"
        self.record("untracked", preview * 42 + "最后一次是" + quote + "。", "11:00")
        self.record("another-old", "我们还一起试过一个节拍器。", "11:30")
        self.recent_policy_fillers()
        self.opportunity()
        now = "2020-06-01T14:10:00+00:00"
        context = self.bridge.open_turn(self.scope, "chance")
        self.assertEqual(context["conversation_progress"], [])
        self.assertIn("untracked", {item["event_id"] for item in context["experience_hints"]})
        self.assertNotIn("untracked", {item["event_id"] for item in context["recent_events"]})

        skipped = self.bridge.run_turn(
            self.scope, "chance", lambda _context, _exchanges: {"decision": {"action": "skip"}}, now=now,
        )
        self.assertEqual(skipped, {"action": "skip"})

        excerpt_speech = self.speech("untracked", preview)
        with self.assertRaisesRegex(ValueError, "recent timing evidence"):
            self.bridge.validate_decision(self.scope, "chance", {
                **excerpt_speech, "evidence_ids": ["untracked", "another-old"],
            }, now=now)
        self.record("cue", "十分钟后就开始弦乐合练，我正在做热身。", "13:55",
                    metadata={"topic_anchor_id": "untracked"})
        excerpt_speech["evidence_ids"].append("cue")
        from_excerpt = self.bridge.run_turn(
            self.scope, "chance", lambda _context, _exchanges: {"decision": excerpt_speech},
            now=now, include_attribution=True,
        )
        self.assertEqual(from_excerpt["attribution"]["used_evidence_ids"], ["untracked", "cue"])
        speech = {**excerpt_speech, "experience_quote": quote}
        with self.assertRaises(ValueError):
            self.bridge.run_turn(
                self.scope, "chance", lambda _context, _exchanges: {"decision": speech},
                now=now, include_attribution=True,
            )
        accepted = self.bridge.run_turn(
            self.scope, "chance", self.reads_then_speaks(speech), now=now, include_attribution=True,
        )
        self.assertEqual(accepted["decision"]["experience_quote"], quote)
        self.assertEqual(accepted["attribution"]["used_evidence_ids"], ["untracked", "cue"])

    def test_topic_closed_after_discovery_is_rechecked_before_speaking(self):
        self.record("practice", "上回我们一起练了双音和切分拍。", "11:00")
        initial = self.progress("practice", "unfinished", "12:00")
        self.recent_policy_fillers()
        self.record("cue", "我快到排练室了。", "13:55", metadata={"topic_anchor_id": "practice"})
        self.opportunity()
        speech = self.speech("practice", "一起练了双音和切分拍")
        speech["evidence_ids"].append("cue")
        adapter = self.reads_then_speaks(speech)
        self.assertIn(
            "practice", {row["event_id"] for row in self.bridge.open_turn(self.scope, "chance")["experience_hints"]},
        )
        self.assertEqual(self.bridge.run_turn(
            self.scope, "chance", adapter, now="2020-06-01T14:05:00+00:00",
        )["action"], "speak")

        self.progress("practice", "closed", "14:07", prior=initial)
        with self.assertRaisesRegex(ValueError, "closed"):
            self.bridge.run_turn(self.scope, "chance", adapter, now="2020-06-01T14:08:00+00:00")


if __name__ == "__main__":
    unittest.main()
