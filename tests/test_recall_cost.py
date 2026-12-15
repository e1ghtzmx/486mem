"""Check the cost and result contract of the ordinary structured recall entry point."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_framework import MemoryStore, Scope


class RecallCostTests(unittest.TestCase):
    def test_limited_results_with_hundreds_of_shared_source_memories(self):
        directory = self.enterContext(TemporaryDirectory())
        store = MemoryStore(Path(directory) / "recall.sqlite3")
        scope = Scope("lab", "assistant", "person", "conversation")
        for event_id, minute in (("a", 0), ("z", 1), *((f"t{i}", i + 2) for i in range(5))):
            store.record_event(scope, event_id=event_id, kind="user_message", text="shared history",
                               occurred_at=f"2020-01-01T00:{minute:02}:00+00:00")
        for i in range(520):
            winner = i >= 515
            event = f"t{i - 515}" if winner else "z"
            r = store.propose(scope, {
                "operation": "add", "kind": "habit", "subject": f"habit {i}", "predicate": "mode",
                "value": "quiet", "evidence_ids": ["z", "a"], "weight": 95 if winner else 5,
                "proposal_id": f"p{i}",
            }, event_id=event, approved=True)
            self.assertEqual(r["status"], "applied")

        connect = store._connect
        statements = []

        def traced_connect():
            db = connect()
            db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
            db.set_trace_callback(statements.append)
            return db

        with patch.object(store, "_connect", traced_connect):
            hits = store.recall(scope, intent="habit", limit=5, confirmed_only=True)
            queries = [s for s in statements if s.lstrip().upper().startswith(("WITH", "SELECT"))]
            self.assertLessEqual(len(queries), 16)
            self.assertEqual([h["subject"] for h in hits], [f"habit {i}" for i in range(519, 514, -1)])
            self.assertEqual([h["related_memories"] for h in hits], [519] * 5)
            self.assertTrue(all(h["evidence_ids"] == sorted(h["evidence_ids"]) for h in hits))
            self.assertTrue(all({"a", "z"} <= set(h["evidence_ids"]) for h in hits))

            statements.clear()
            self.assertEqual(store.recall(scope, "absentterm", limit=5), [])
            self.assertLessEqual(sum(s.lstrip().upper().startswith(("WITH", "SELECT")) for s in statements), 2)
