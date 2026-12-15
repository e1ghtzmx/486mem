from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_framework import lexical_index, MemoryStore, Scope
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

    def test_large_original_and_query_cross_multiple_sql_batches(self):
        store = MemoryStore(self.path)
        text = ' '.join(f'term{i}' for i in range(560))
        self.record(store, 'many', text)
        self.record(store, 'last', 'term559')
        self.assertCountEqual(self.compare(store, text), ['many', 'last'])
        self.compare(store, 'term0 term239 term240 term559')

    def test_batch_import_preserves_order_references_and_retry(self):
        store = MemoryStore(self.path)
        history = [dict(event_id='source', occurred_at=at(1), kind='user_message', text='ceramic stamp'),
                   dict(event_id='reply', occurred_at=at(2), kind='assistant_message', text='stamp confirmed',
                        related_to='source', metadata={'used_evidence_ids': ['source'], 'topic_anchor_id': 'source'})]
        with patch.object(lexical_index, '_tokens', wraps=_tokens) as tokenizer:
            first = store.record_events(self.room, iter(history))
            self.assertEqual([r['event_id'] for r in first], ['source', 'reply'])
            self.assertEqual(store.record_events(self.room, history), first)
            self.assertEqual(store.record_event(self.room, **history[0]), first[0])
            self.assertEqual(tokenizer.call_count, 2)
        self.assertEqual(store.record_events(self.room, []), [])
        self.assertCountEqual(self.compare(store, 'stamp'), ['source', 'reply'])
        with closing(store._connect()) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT event_id,source_id FROM event_sources')],
                             [('reply', 'source')])

    def test_batch_import_failure_rolls_back_evidence_and_derived_indices(self):
        store = MemoryStore(self.path)
        source = dict(event_id='first', occurred_at=at(1), kind='user_message', text='sample')
        reply = dict(event_id='reply', occurred_at=at(2), kind='assistant_message', text='sample',
                     metadata={'used_evidence_ids': ['first']})
        missing = dict(source, event_id='broken', related_to='absent')
        for bad, message in ((missing, 'unavailable'), (dict(source, text='other'), 'already been used')):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                store.record_events(self.room, [source, reply, bad])
            with closing(store._connect()) as db:
                for table in ('events', 'event_sources', 'lexical_documents', 'lexical_postings',
                              'lexical_scopes', 'lexical_dirty'):
                    self.assertEqual(db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0], 0)

    def test_batch_import_snapshots_metadata_reused_by_iterator(self):
        store = MemoryStore(self.path)
        metadata = {'used_evidence_ids': []}
        def history():
            for i in range(3):
                metadata['used_evidence_ids'][:] = [str(i-1)] if i else []
                yield dict(event_id=str(i), occurred_at=at(i), kind='user_message', metadata=metadata)

        imported = store.record_events(self.room, history())
        metadata['used_evidence_ids'].clear()
        self.assertEqual([r['metadata']['used_evidence_ids'] for r in imported], [[], ['0'], ['1']])
        self.assertEqual([store.get_event(self.room, str(i)) for i in range(3)], imported)
        with closing(store._connect()) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT event_id,source_id FROM event_sources ORDER BY event_id')],
                             [('1', '0'), ('2', '1')])

    def test_text_key_upgrade_is_atomic_and_preserves_pending_updates(self):
        # f5ee0db table shapes; trigger names are retained here for the DDL swap.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(SCHEMA)
            db.executescript('''
                CREATE TABLE lexical_dirty(scope,event_id,PRIMARY KEY(scope,event_id)) WITHOUT ROWID;
                CREATE TABLE lexical_documents(scope,event_id,kind,occurred_at,token_count,text_digest,
                    PRIMARY KEY(scope,event_id)) WITHOUT ROWID;
                CREATE INDEX lexical_time ON lexical_documents(scope,occurred_at DESC,event_id);
                CREATE TABLE lexical_postings(scope,term,event_id,frequency,
                    PRIMARY KEY(scope,term,event_id)) WITHOUT ROWID;
                CREATE INDEX lexical_by_event ON lexical_postings(scope,event_id);
            ''')
            for name in ('lexical_insert', 'lexical_edit', 'lexical_delete', 'lexical_document_delete'):
                db.execute(f'CREATE TRIGGER {name} AFTER INSERT ON events BEGIN SELECT 1; END')
            for scope, key, text in ((self.room, 'same', 'gallery'), (self.other, 'same', 'park'),
                                     (self.room, 'edited', 'kiln')):
                db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,0)',
                           (scope.key, key, 'user_message', at(1), text, None, '{}'))
                if key == 'edited':
                    db.execute('INSERT INTO lexical_dirty VALUES(?,?)', (scope.key, key))
                else:
                    db.execute('INSERT INTO lexical_documents VALUES(?,?,?,?,?,?)',
                               (scope.key, key, 'user_message', at(1), 1, hashlib.sha256(text.encode()).digest()))
                    db.execute('INSERT INTO lexical_postings VALUES(?,?,?,1)', (scope.key, text, key))

        with closing(sqlite3.connect(self.path)) as db:
            def deny_final_drop(action, table, *_):
                if action == sqlite3.SQLITE_DROP_TABLE and table == 'lexical_old_docs':
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            db.set_authorizer(deny_final_drop)
            with self.assertRaises(sqlite3.DatabaseError):
                lexical_index.install(db)
            self.assertIsNone(db.execute("SELECT name FROM sqlite_master WHERE name='lexical_scopes'").fetchone())
            self.assertEqual(db.execute('SELECT term FROM lexical_postings ORDER BY term').fetchall(),
                             [('gallery',), ('park',)])

        with ThreadPoolExecutor(2) as pool:
            stores = list(pool.map(MemoryStore, [self.path, self.path]))
        with patch.object(lexical_index, '_tokens', wraps=_tokens) as tokens:
            self.assertCountEqual(self.compare(stores[0], 'gallery kiln'), ['same', 'edited'])
            self.assertEqual([c.args[0] for c in tokens.call_args_list], ['kiln', 'gallery kiln'])
        self.assertEqual(self.compare(stores[1], 'park'), [])
        with closing(stores[1]._connect()) as db, db:
            db.execute('DELETE FROM events WHERE scope=? AND event_id=?', (self.other.key, 'same'))
            self.assertEqual(db.execute('SELECT count(*) FROM lexical_postings').fetchone()[0], 2)
            self.assertEqual([r[0] for r in db.execute('SELECT scope FROM lexical_scopes')], [self.room.key])
            db.execute('DELETE FROM events WHERE scope=? AND event_id=?', (self.room.key, 'edited'))
            self.assertEqual(db.execute('SELECT count(*) FROM lexical_scopes').fetchone()[0], 1)
            db.execute('DELETE FROM events WHERE scope=?', (self.room.key,))
            self.assertEqual(db.execute('SELECT count(*) FROM lexical_scopes').fetchone()[0], 0)
