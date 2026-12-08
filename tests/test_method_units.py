"""Upgrades, exact ties and invalidation for the persisted normalized method vectors."""
from contextlib import closing
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from memory_framework import MemoryStore, Scope
from memory_framework.hybrid_cache import _pack_unit, load_units, save_vectors
from memory_framework.hybrid_rank import _unit, rank_neighbors, rank_units


class MethodUnitTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "history.sqlite3"
        self.store = MemoryStore(self.path)
        self.room = Scope("test", "bot", "person", "room")

    def record(self, key):
        return self.store.record_event(self.room, event_id=key, kind="user_message",
                                       text=key + " 原话", occurred_at="2020-01-01T00:00:00Z")

    def test_legacy_float32_upgrade_preserves_exact_scores_and_survives_a_new_process(self):
        first = struct.pack("<3f", 0.1, 0.2, 0.97467943)
        second = struct.pack("<3f", 0.1, 0.20000002, 0.97467943)
        archived = {"z": first, "a": first, "near": second, "none": None}
        for key in archived:
            self.record(key)
        # A file from before the binary64 units were introduced.
        with self.store._write() as db:
            db.execute("""CREATE TABLE method_vectors (scope TEXT NOT NULL, event_id TEXT NOT NULL,
                encoder TEXT NOT NULL, vector BLOB, PRIMARY KEY(scope,event_id))""")
            db.executemany("INSERT INTO method_vectors VALUES(?,?,?,?)",
                           [(self.room.key, key, "v1", blob) for key, blob in archived.items()])
        with patch("memory_framework.hybrid_cache._pack_unit", wraps=_pack_unit) as pack:
            units = load_units(self.store, self.room, "v1", list(archived))
            self.assertEqual(pack.call_count, 3)
        self.assertIsNone(units["none"])
        self.assertEqual(load_units(self.store, self.room, "v2", list(archived)), {})
        query = (0.0123456, 0.656789, 0.85067)
        reference = rank_neighbors(query, [{"id": k, "text": k} for k in archived if archived[k]],
                                   [struct.unpack("<3f", v) for v in archived.values() if v], limit=3)
        ranked = rank_units(_unit(query), units, None, 3)
        self.assertEqual(ranked, [{k: r[k] for k in ("id", "similarity")} for r in reference])
        self.assertLess([r["id"] for r in ranked].index("a"), [r["id"] for r in ranked].index("z"))
        code = """
import json, sys
from unittest.mock import patch
from memory_framework import MemoryStore, Scope
from memory_framework.hybrid_cache import load_units
with patch('memory_framework.hybrid_cache._pack_unit', side_effect=AssertionError('renormalized')):
    rows = load_units(MemoryStore(sys.argv[1]), Scope('test','bot','person','room'), 'v1', ['a','none'])
print(json.dumps({'a': list(rows['a']), 'none': rows['none']}))
"""
        out = subprocess.run([sys.executable, "-B", "-c", code, str(self.path)],
                             cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(out.stdout), {"a": list(units["a"]), "none": None})

    def test_vector_edits_replacement_and_deletion_invalidate_only_derived_unit(self):
        row = self.record("item")
        load_units(self.store, self.room, "v1", ["item"])
        save_vectors(self.store, self.room, "v1", [(row, (0.0, 1.0))])
        save_vectors(self.store, self.room, "v2", [(self.record("control"), (1.0, 0.0))])
        for statement, expected in [
            ("UPDATE method_vectors SET vector=? WHERE scope=? AND event_id=? AND encoder=?", (1.0, 0.0)),
            ("INSERT OR REPLACE INTO method_vectors(vector,scope,event_id,encoder) VALUES(?,?,?,?)", None),
        ]:
            raw = struct.pack("<2f", *expected) if expected else None
            with self.store._write() as db:
                db.execute(statement, (raw, self.room.key, "item", "v1"))
                self.assertIsNone(db.execute("SELECT unit FROM method_units WHERE encoder='v1'").fetchone())
                self.assertIsNotNone(db.execute("SELECT unit FROM method_units WHERE encoder='v2'").fetchone())
            value = load_units(self.store, self.room, "v1", ["item"])["item"]
            self.assertEqual(tuple(value) if value is not None else None, expected)
        with self.store._write() as db:
            db.execute("DELETE FROM method_vectors WHERE encoder='v2'")
            self.assertIsNone(db.execute("SELECT 1 FROM method_units").fetchone())
        self.assertEqual(load_units(self.store, self.room, "v2", ["control"]), {})

    def test_switch_encoder_discards_obsolete_normalized_material(self):
        row = self.record("item")
        load_units(self.store, self.room, "previous", ["item"])
        save_vectors(self.store, self.room, "previous", [(row, (0.0, 1.0))])
        save_vectors(self.store, self.room, "current", [(row, (1.0, 0.0))])
        self.assertEqual(load_units(self.store, self.room, "previous", ["item"]), {})
        with closing(self.store._connect()) as db, db:
            self.assertEqual([x[0] for x in db.execute("SELECT encoder FROM method_units")], ["current"])
            db.execute("DELETE FROM events WHERE event_id='item'")
            self.assertIsNone(db.execute("SELECT 1 FROM method_units").fetchone())

    def test_edit_replace_redact_delete_original_remove_both_vector_projections(self):
        load_units(self.store, self.room, "v1", [])
        mutations = [
            "UPDATE events SET text='新内容' WHERE event_id=?",
            """INSERT OR REPLACE INTO events SELECT scope,event_id,kind,occurred_at,'另一条',
               related_to,metadata,redacted FROM events WHERE event_id=?""",
            "UPDATE events SET redacted=1, text='' WHERE event_id=?",
            "DELETE FROM events WHERE event_id=?",
        ]
        for i, sql in enumerate(mutations):
            key = "event" + str(i)
            row = self.record(key)
            save_vectors(self.store, self.room, "v1", [(row, (0.6, 0.8))])
            with closing(self.store._connect()) as db, db:
                db.execute(sql, (key,))
                for table in ("method_vectors", "method_units"):
                    self.assertIsNone(db.execute(f"SELECT 1 FROM {table} WHERE event_id=?", (key,)).fetchone())
            save_vectors(self.store, self.room, "v1", [(row, (0.6, 0.8))])
            self.assertEqual(load_units(self.store, self.room, "v1", [key]), {})
