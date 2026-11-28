"""Conversation-progress behavior and attribution of proactive openings."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryBridge, MemoryStore, Scope


class ConversationProgressTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "progress.sqlite3")
        self.scope = Scope("music-school", "practice-companion", "mina", "private")
        self.bridge = MemoryBridge(self.store)

    def record(self, event_id, text, at, *, kind="user_message", topic_anchor_id=None, metadata=None):
        if topic_anchor_id is not None:
            metadata = {**(metadata or {}), "topic_anchor_id": topic_anchor_id}
        self.store.record_event(
            self.scope, event_id=event_id, kind=kind, occurred_at=at, text=text, metadata=metadata,
        )

    def opportunity(self, event_id="offer", at="2020-06-01T14:00:00+00:00"):
        self.record(event_id, "", at, kind="opportunity",
                    metadata={"allowed": True, "expires_at": "2020-06-01T16:00:00+00:00"})
        return event_id

    def proposal(self, event_id, anchor, state, *, prior=None, **details):
        data = {
            "proposal_id": "state-" + event_id,
            "value": {"state": state, **details},
            "evidence_ids": [event_id],
        }
        if prior is None:
            return {
                **data, "operation": "add", "kind": "progress",
                "subject": anchor, "predicate": "conversation_progress",
            }
        return {
            **data, "operation": "revise", "relation": "supersession",
            "memory_id": prior["memory_id"],
            "base_version": prior.get("head_version", prior.get("version")),
        }

    def set_progress(self, event_id, anchor, state, *, prior=None, **details):
        return self.bridge.call_tool(self.scope, event_id, "memory_propose",
                                     self.proposal(event_id, anchor, state, prior=prior, **details))

    @staticmethod
    def speech(anchor, quote, *, topic="节拍练习"):
        return {
            "action": "speak", "reply": "昨天的话题让我想到另一个练法。", "topic": topic,
            "reason": "接着昨天聊过的具体练习", "evidence_ids": [anchor], "experience_quote": quote,
        }

    def decision_at(self, opportunity, decision, *, now="2020-06-01T14:10:00+00:00"):
        return self.bridge.validate_decision(self.scope, opportunity, decision, now=now)

    def progress_for(self, turn, anchor):
        return next(row for row in turn["conversation_progress"] if row["anchor_id"] == anchor)

    def test_unfinished_topic_can_speak_and_empty_opportunity_can_skip(self):
        empty = self.opportunity("empty", "2020-06-01T12:00:00+00:00")
        self.assertEqual(self.bridge.open_turn(self.scope, empty)["conversation_progress"], [])
        self.assertEqual(self.bridge.run_turn(
            self.scope, empty, lambda _context, _exchanges: {"decision": {"action": "skip"}},
            now="2020-06-01T12:01:00+00:00",
        ), {"action": "skip"})

        self.record("rhythm", "昨天我们一起用跺脚练习三拍子。", "2020-06-01T12:10:00+00:00")
        self.record("still", "上次的话题还没聊完。", "2020-06-01T13:00:00+00:00", topic_anchor_id="rhythm")
        saved = self.set_progress("still", "rhythm", "unfinished", next_step="讨论分句")
        self.assertEqual(saved["status"], "applied")
        offer = self.opportunity()
        state = self.progress_for(self.bridge.open_turn(self.scope, offer), "rhythm")
        self.assertEqual((state["state"], state["next_step"]), ("unfinished", "讨论分句"))
        with self.assertRaises(ValueError):
            self.decision_at(offer, {**self.speech("rhythm", "用跺脚练习三拍子"), "evidence_ids": []})
        with self.assertRaises(ValueError):
            self.decision_at(offer, self.speech("still", "上次的话题还没聊完"))
        self.assertEqual(self.decision_at(offer, self.speech("rhythm", "用跺脚练习三拍子"))["action"], "speak")

    def test_awaiting_follow_up_waits_until_the_confirmed_review_time(self):
        self.record("rhythm", "我们讨论过用打拍子练这段节拍。", "2020-06-01T12:00:00+00:00")
        self.record("unscheduled", "等我自己试完再聊。", "2020-06-01T13:00:00+00:00", topic_anchor_id="rhythm")
        prior = self.set_progress("unscheduled", "rhythm", "awaiting_follow_up", next_step="等待用户试完")
        self.assertEqual(prior["status"], "applied")
        offer = self.opportunity()
        talk = self.speech("rhythm", "用打拍子练这段节拍")
        self.assertEqual(self.decision_at(offer, {"action": "skip"}), {"action": "skip"})
        with self.assertRaises(ValueError):
            self.decision_at(offer, talk)

        review_at = "2020-06-01T14:35:00+00:00"
        self.record("scheduled", "我们约定今天十四点三十五回来聊。", "2020-06-01T14:20:00+00:00",
                    topic_anchor_id="rhythm")
        updated = self.set_progress("scheduled", "rhythm", "awaiting_follow_up", prior=prior,
                                    next_step="回顾练习结果", review_at=review_at)
        self.assertEqual(updated["status"], "applied")
        planned = self.opportunity("planned", "2020-06-01T14:30:00+00:00")
        state = self.progress_for(self.bridge.open_turn(self.scope, planned), "rhythm")
        self.assertEqual(state["state"], "awaiting_follow_up")
        self.assertEqual(datetime.fromisoformat(state["review_at"]), datetime.fromisoformat(review_at))
        self.assertEqual(self.decision_at(planned, {"action": "wait", "review_at": review_at},
                                         now="2020-06-01T14:34:00+00:00")["action"], "wait")
        with self.assertRaises(ValueError):
            self.decision_at(planned, talk, now="2020-06-01T14:34:00+00:00")
        self.assertEqual(self.decision_at(planned, talk, now=review_at)["action"], "speak")

    def test_late_closure_rechecks_linked_evidence_without_blocking_other_topics(self):
        self.record("rhythm", "我们一起打节拍练了开头。", "2020-06-01T12:00:00+00:00")
        self.record("detail", "三连音部分还可以再试一次。", "2020-06-01T12:10:00+00:00",
                    topic_anchor_id="rhythm")
        self.record("guitar", "我们上次还聊过整理吉他的弦。", "2020-06-01T12:20:00+00:00")
        initial = self.set_progress("rhythm", "rhythm", "unfinished")
        offer = self.opportunity()
        self.record("done", "节拍练习这件事已经解决，到此为止。", "2020-06-01T14:06:00+00:00",
                    topic_anchor_id="rhythm")
        change = {
            "name": "memory_propose",
            "arguments": self.proposal("done", "rhythm", "closed", prior=initial),
        }

        def close_topic(_context, exchanges):
            if not exchanges:
                return {"tool_calls": [change]}
            outcome = exchanges[0]["tool_results"][0]["result"]
            self.assertEqual(outcome["status"], "applied")
            self.assertGreater(outcome["version"], initial["version"])
            return {"decision": {"action": "speak", "reply": "好，这个练习收尾了。"}}

        self.bridge.run_turn(self.scope, "done", close_topic)
        state_at_creation = self.progress_for(self.bridge.open_turn(self.scope, offer), "rhythm")
        self.assertEqual(state_at_creation["state"], "unfinished")
        talk = self.speech("detail", "三连音部分还可以再试一次")
        self.assertEqual(self.decision_at(offer, talk, now="2020-06-01T14:05:00+00:00")["action"], "speak")
        with self.assertRaises(ValueError):
            self.decision_at(offer, talk, now="2020-06-01T14:06:00+00:00")
        self.assertEqual(self.decision_at(offer, {"action": "skip"}), {"action": "skip"})
        guitar = self.speech("guitar", "整理吉他的弦", topic="吉他弦")
        self.assertEqual(self.decision_at(offer, guitar)["action"], "speak")

    def test_no_revisit_cannot_be_reopened_by_model_but_allows_direct_user_question(self):
        self.record("rhythm", "我们一起打节拍练了开头。", "2020-06-01T12:00:00+00:00")
        self.record("boundary", "以后这件事不要主动提。", "2020-06-01T13:00:00+00:00",
                    topic_anchor_id="rhythm")
        restricted = self.set_progress("boundary", "rhythm", "do_not_revisit")
        self.assertEqual(restricted["status"], "applied")
        offer = self.opportunity()
        state = self.progress_for(self.bridge.open_turn(self.scope, offer), "rhythm")
        self.assertEqual(state["state"], "do_not_revisit")
        talk = self.speech("rhythm", "一起打节拍练了开头")
        with self.assertRaises(ValueError):
            self.decision_at(offer, talk)

        self.record("direct", "你还记得我们当时练的是什么吗？", "2020-06-01T14:30:00+00:00")
        direct = self.bridge.validate_decision(self.scope, "direct", {
            "action": "speak", "reply": "记得，我们练的是怎么用节拍带动开头。",
            "evidence_ids": ["rhythm"],
        })
        self.assertEqual(direct["action"], "speak")
        self.record("reopen", "现在可以恢复这个话题了。", "2020-06-01T14:45:00+00:00", topic_anchor_id="rhythm")
        change = self.proposal("reopen", "rhythm", "unfinished", prior=restricted)
        suggested = self.bridge.call_tool(self.scope, "reopen", "memory_propose", change)
        self.assertEqual(suggested["status"], "needs_confirmation")
        self.assertEqual(self.progress_for(
            self.bridge.open_turn(self.scope, self.opportunity("late", "2020-06-01T14:46:00+00:00")), "rhythm",
        )["state"], "do_not_revisit")
        self.assertEqual(self.store.propose(self.scope, change, event_id="reopen", approved=True)["status"], "applied")
        self.assertEqual(self.decision_at("late", talk, now="2020-06-01T14:47:00+00:00")["action"], "speak")

    def test_progress_proposal_requires_the_current_user_event_as_evidence(self):
        self.record("rhythm", "我们一起打节拍练了开头。", "2020-06-01T12:00:00+00:00")
        self.record("unrelated", "另一件事已经结束了。", "2020-06-01T13:00:00+00:00")
        later = self.opportunity()
        proposal = {**self.proposal("unrelated", "rhythm", "closed"), "evidence_ids": ["rhythm"]}
        result = self.bridge.call_tool(self.scope, "unrelated", "memory_propose", proposal)
        self.assertEqual(result["status"], "rejected")
        disallowed = self.bridge.call_tool(self.scope, later, "memory_propose",
                                          self.proposal(later, "rhythm", "closed"))
        self.assertEqual(disallowed["status"], "rejected")
        self.assertEqual(self.bridge.open_turn(self.scope, later)["conversation_progress"], [])

    def test_processing_an_older_message_late_does_not_reopen_a_topic(self):
        self.record("rhythm", "我们一起打节拍练了开头。", "2020-06-01T12:00:00+00:00")
        self.record("older", "等会可以继续聊节拍。", "2020-06-01T12:30:00+00:00", topic_anchor_id="rhythm")
        self.record("boundary", "以后不要再主动提节拍了。", "2020-06-01T13:00:00+00:00",
                    topic_anchor_id="rhythm")
        restricted = self.set_progress("boundary", "rhythm", "do_not_revisit")
        replay = self.set_progress("older", "rhythm", "unfinished", prior=restricted)
        self.assertEqual(replay["status"], "stale_version")
        offer = self.opportunity()
        state = self.progress_for(self.bridge.open_turn(self.scope, offer), "rhythm")
        self.assertEqual(state["state"], "do_not_revisit")
        with self.assertRaises(ValueError):
            self.decision_at(offer, self.speech("rhythm", "一起打节拍练了开头"))


if __name__ == "__main__":
    unittest.main()
