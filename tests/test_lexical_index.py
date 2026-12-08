from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_framework import MemoryStore, Scope
from memory_framework.hybrid_rank import _tokens, lexical_rank
from memory_framework.store import SCHEMA


def at(second):
    return f"2020-01-01T00:00:{second:02d}.000000+00:00"


class LexicalIndexTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "memory.sqlite3"
        self.room = Scope("tenant", "bot", "person", "one")
        self.other = Scope("tenant", "bot", "person", "two")

    def record(self, store, key, text, second=1, kind="user_message", scope=None, **kwargs):
        return store.record_event(scope or self.room, event_id=key, occurred_at=at(second), kind=kind,
                                  text=text, **kwargs)

    def compare(self, store, query, anchor=None, **window):
        rows = list(store.iter_recall_sources(self.room, **window))
        expected = lexical_rank(query, [{"id": r["event_id"], "text": r["text"]}
                                        for r in rows if r["event_id"] != anchor], limit=8)
        visible, actual = store.hybrid_lexical_snapshot(self.room, query, anchor_event_id=anchor, **window)
        self.assertEqual(list(visible.items()), [(r["event_id"], hashlib.sha256(r["text"].encode()).digest())
                                                 for r in rows])
        self.assertEqual(actual, expected)
        return [r["id"] for r in actual]

    def test_exact_corpus_frequencies_and_lengths_for_filtered_windows(self):
        store = MemoryStore(self.path)
        self.record(store, "empty", "   ")
        self.record(store, "zero-tokens", "‼ 单")  # Visible original, zero BM25 length.
        self.record(store, "tieb", "门牌 蓝门牌 蓝牌")
        self.record(store, "tiea", "门牌 蓝门牌 蓝牌")
        self.record(store, "early", "门牌 A7")
        self.record(store, "other-kind", "A7 门牌 门牌", 2, "assistant_message")
        self.record(store, "notes", "门牌", 2, "feedback")
        self.record(store, "late", "A7 台灯 あ", 3)
        self.record(store, "blank", "无词", scope=self.other)
        self.record(store, "early", "门牌" * 25, scope=self.other)
        for window in ({}, {"since": at(2)}, {"as_of": at(2)}, {"known_at": at(1)},
                       {"exclude_event_id": "early"}, {"kinds": ["assistant_message"]}, {"kinds": []}):
            for query in ("门牌 台灯 あ A7 门牌", "XYZ", "", "单"):
                with self.subTest(window=window, query=query):
                    self.compare(store, query, **window)
                    self.compare(store, query, anchor="tieb", **window)

    def test_restriction_keeps_initiative_term_statistics_separate(self):
        store = MemoryStore(self.path)
        self.record(store, "public", "印章 底面")
        self.record(store, "hidden", "印章 印章")
        self.record(store, "derived", "印章", 2, metadata={"used_evidence_ids": ["hidden"]})
        made = store.propose(self.room, {"proposal_id": "fact", "operation": "add", "kind": "fact",
                             "subject": "private", "predicate": "has", "value": "印章", "evidence_ids": ["hidden"]},
                             event_id="hidden", approved=True)
        store.propose(self.room, {"proposal_id": "privacy", "operation": "restrict", "memory_id": made["memory_id"],
                      "base_version": made["version"], "evidence_ids": ["hidden"], "value": True},
                      event_id="hidden", approved=True)
        self.assertCountEqual(self.compare(store, "印章"), ["public", "hidden", "derived"])
        self.assertEqual(self.compare(store, "印章", for_initiative=True), ["public"])

    def test_index_on_write_once_and_discard_edited_deleted_or_redacted_terms(self):
        store = MemoryStore(self.path)
        with patch("memory_framework.lexical_index._tokens", side_effect=ValueError("failed tokenizer")):
            with self.assertRaisesRegex(ValueError, "failed tokenizer"):
                self.record(store, "item", "手印 动作")
        self.assertIsNone(store.get_event(self.room, "item"))
        with patch("memory_framework.lexical_index._tokens", wraps=_tokens) as tokenizer:
            self.record(store, "item", "手印 动作")
            self.record(store, "item", "手印 动作")  # Retried write.
            self.compare(store, "手印")
            self.compare(store, "动作")
            self.assertEqual([c.args[0] for c in tokenizer.call_args_list], ["手印 动作", "手印", "动作"])
        with closing(store._connect()) as db, db:
            db.execute("UPDATE events SET text='校样效果' WHERE event_id='item'")
            self.assertEqual(db.execute("SELECT count(*) FROM lexical_postings").fetchone()[0], 0)
        self.assertEqual(self.compare(store, "手印"), [])
        self.assertEqual(self.compare(store, "校样"), ["item"])
        with closing(store._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO events VALUES(?,?,?,?,?,?,?,0)",
                       (self.room.key, "item", "feedback", at(1), "反馈", None, "{}"))
        self.assertEqual(self.compare(store, "校样 反馈"), [])
        for operation in ("UPDATE events SET redacted=1", "DELETE FROM events"):
            self.record(store, "extra" + operation, "存档")
            with closing(store._connect()) as db, db:
                db.execute(operation)
                self.assertEqual(db.execute("SELECT count(*) FROM lexical_postings").fetchone()[0], 0)
            self.assertEqual(self.compare(store, "存档 校样"), [])

    def test_old_database_backfill_is_retryable_and_concurrent(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(SCHEMA)
            db.executemany("INSERT INTO events VALUES(?,?,?,?,?,?,?,0)",
                           [(self.room.key, f"e{i}", "user_message", at(1), f"玻璃标记{i}", None, "{}")
                            for i in range(10)])
        store = MemoryStore(self.path)
        with patch("memory_framework.lexical_index._tokens", side_effect=ValueError("failed tokenizer")):
            with self.assertRaisesRegex(ValueError, "failed tokenizer"):
                store.hybrid_lexical_snapshot(self.room, "玻璃")
        with closing(store._connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM lexical_dirty").fetchone()[0], 10)
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(lambda q: store.hybrid_lexical_snapshot(self.room, q), ["玻璃", "玻璃"])
        self.assertEqual(first, second)
        self.assertEqual(self.compare(store, "玻璃"), [f"e{i}" for i in range(8)])
        with closing(store._connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM lexical_dirty").fetchone()[0], 0)
