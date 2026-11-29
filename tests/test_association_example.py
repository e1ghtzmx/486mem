"""Offline checks for the one-recall association example."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.association import build_trials, cue_messages, load_cases, parse_answer, retrieve
from examples.association_archive import build_archive_trials, goal_method_cue_messages, parse_goal_method_cue
from memory_framework import MemoryStore


class AssociationExampleTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = MemoryStore(Path(directory) / "association.sqlite3")
        useful = {"id": "owned", "text": "备用的榫卯木夹放在工位左侧。"}
        decoy = {"id": "borrowed", "text": "同事的榫卯木夹已经归还。"}
        self.case = {
            "id": "workshop",
            "recent": ["刚才顺路去木工房看过榫卯木夹。"],
            "original": "今天能不能用上榫卯木夹？",
            "changed": "现在先做一个纸模型吧。",
            "useful": [useful],
            "decoy": [decoy],
        }
        self.trials = {(trial["goal"], trial["condition"]): trial
                       for trial in build_trials(self.store, [self.case])}

    def test_cue_receives_only_current_goal_and_recent_context(self):
        for goal in ("original", "changed"):
            current, recent = self.case[goal], self.case["recent"]
            messages = cue_messages(current, recent)
            with self.subTest(goal=goal):
                self.assertEqual([item["role"] for item in messages], ["system", "user"])
                self.assertEqual(json.loads(messages[1]["content"]), {"current": current, "recent": recent})

    def test_goal_method_prompt_only_sees_current_and_recent(self):
        current, recent = self.case["original"], self.case["recent"]
        messages = goal_method_cue_messages(current, recent)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertEqual(json.loads(messages[1]["content"]), {"current": current, "recent": recent})
        system = messages[0]["content"]
        self.assertRegex(system, r'(?s)\bgoal\b.*\bmethods\b.*\bquery\b')
        for record in (*self.case["useful"], *self.case["decoy"]):
            self.assertNotIn(record["text"], system)

    def test_goal_method_cue_normalizes_text_and_validates_search_or_direct(self):
        cue = {"goal": " 自己找准位置 ", "methods": [" 对照形状 ", " 给每样东西一个标记 "], "query": " 形状 标记 "}
        self.assertEqual(parse_goal_method_cue(cue), {
            "goal": "自己找准位置", "methods": ["对照形状", "给每样东西一个标记"], "query": "形状 标记",
        })
        self.assertEqual(parse_goal_method_cue({"goal": " 直接答 ", "methods": [], "query": "  "}), {
            "goal": "直接答", "methods": [], "query": "",
        })
        for invalid in (
            {"goal": "\t"}, {"goal": "字" * 121}, {"goal": False},
            {"methods": "对照形状"}, {"methods": ["对照形状"] * 4}, {"methods": ["  "]},
            {"methods": ["字" * 121]}, {"methods": [False]}, {"methods": []},
            {"query": "\t"}, {"query": "？！"}, {"query": "字" * 121}, {"unexpected": True},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_goal_method_cue({**cue, **invalid})
        with self.assertRaises(ValueError):
            parse_goal_method_cue({"goal": "找准位置", "query": "形状"})

    def test_conditions_isolate_old_records_and_keep_current_and_recent_fixed(self):
        self.assertEqual(len({trial["scope"].key for trial in self.trials.values()}), 6)
        for (goal, condition), trial in self.trials.items():
            with self.subTest(goal=goal, condition=condition):
                self.assertEqual(trial["current"], self.case[goal])
                self.assertEqual(trial["recent"], self.case["recent"])
                seen = retrieve(self.store, trial["scope"], trial["current_id"], "榫卯木夹")
                expected = [{"event_id": row["id"], "text": row["text"]}
                            for row in self.case.get(condition, [])]
                self.assertEqual(seen, expected)

    def test_nonempty_cue_calls_recall_once_excluding_current_and_future(self):
        trial = self.trials["original", "useful"]
        self.store.record_event(
            trial["scope"], event_id="future", kind="user_message",
            occurred_at="2026-06-12T19:00:00Z", text="榫卯木夹明天送来。",
        )
        with patch.object(self.store, "recall", wraps=self.store.recall) as recall:
            seen = retrieve(self.store, trial["scope"], trial["current_id"], "榫卯木夹")
        recall.assert_called_once()
        self.assertEqual([row["event_id"] for row in seen], ["owned"])

    def test_empty_or_punctuation_only_cue_does_not_search(self):
        trial = self.trials["original", "useful"]
        with patch.object(self.store, "recall", wraps=self.store.recall) as recall:
            self.assertEqual(retrieve(self.store, trial["scope"], trial["current_id"], " \t"), [])
            with self.assertRaises(ValueError):
                retrieve(self.store, trial["scope"], trial["current_id"], "……？")
            recall.assert_not_called()

    def test_citation_requires_the_selected_returned_source_and_its_verbatim_quote(self):
        candidates = [{"event_id": "owned", "text": "备用木夹放在工位左侧。"},
                      {"event_id": "borrowed", "text": "同事的木夹已经归还。"}]
        reply = {"reply": "去工位左侧找找。", "used_event_id": "owned", "quote": "工位左侧"}
        self.assertEqual(parse_answer(reply, candidates), reply)
        for invalid, available in (({**reply, "used_event_id": "borrowed"}, candidates),
                                   ({**reply, "quote": "工位左边"}, candidates),
                                   ({**reply, "used_event_id": None}, candidates), (reply, [])):
            with self.subTest(invalid=invalid, available=available), self.assertRaises(ValueError):
                parse_answer(invalid, available)
        direct = {"reply": "先看看手上的工具。", "used_event_id": None, "quote": ""}
        self.assertEqual(parse_answer(direct, []), direct)

    def test_expanded_archive_keeps_the_two_original_goals_and_sources(self):
        original = {case["id"]: case for case in load_cases()}
        trials = {(row["case"]["id"], row["goal"]): row for row in build_archive_trials(self.store)}
        self.assertEqual(len(trials), len(original) * 2)
        for case_id, case in original.items():
            before, after = (trials[(case_id, goal)] for goal in ("original", "changed"))
            with self.subTest(case=case_id):
                self.assertEqual(before["old_ids"], after["old_ids"])
                archived = {event["id"]: event["text"] for event in before["case"]["expanded"]}
                self.assertGreaterEqual(len(archived), 18)
                self.assertTrue(all(event_id.startswith("e-") for event_id in archived))
                for trial in (before, after):
                    goal = trial["goal"]
                    self.assertEqual(trial["current"], case[goal])
                    self.assertEqual(trial["recent"], case["recent"])
                    expected_old_ids = set(case["expected"][goal])
                    expected_texts = {item["text"] for item in case["useful"] if item["id"] in expected_old_ids}
                    self.assertEqual({archived[event_id] for event_id in trial["case"]["expected"][goal]},
                                     expected_texts)
