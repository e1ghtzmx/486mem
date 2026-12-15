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

    def test_two_copy_upgrade_reuses_exact_bytes_and_repairs_a_missing_unit(self):
        for key in ("both", "raw", "none"):
            self.record(key)
        raw = struct.pack("<3f", 0.123, 0.456, 0.789)
        expected = _pack_unit(raw)
        with self.store._write() as db:
            db.execute("""CREATE TABLE method_vectors(scope TEXT,event_id TEXT,encoder TEXT,vector BLOB,
                PRIMARY KEY(scope,event_id))""")
            db.execute("""CREATE TABLE method_units(scope TEXT,event_id TEXT,encoder TEXT,unit BLOB NOT NULL,
                PRIMARY KEY(scope,event_id)) WITHOUT ROWID""")
            db.executemany("INSERT INTO method_vectors VALUES(?,?,?,?)",
                           [(self.room.key, key, "v", blob) for key, blob in
                            (("both", raw), ("raw", raw), ("none", None), ("deleted", raw))])
            db.execute("INSERT INTO method_units VALUES(?,?,?,?)", (self.room.key, "both", "v", expected))
        with patch("memory_framework.hybrid_cache._pack_unit", wraps=_pack_unit) as pack:
            units = load_units(self.store, self.room, "v", ["both", "raw", "none", "deleted"])
            self.assertEqual(pack.call_count, 1)
        self.assertEqual(set(units), {"both", "raw", "none"})
        self.assertIsNone(units["none"])
        with closing(self.store._connect()) as db:
            self.assertEqual(dict(db.execute("SELECT event_id,unit FROM method_units_f64")),
                             {"both": expected, "raw": expected, "none": None})
            for legacy in ("method_vectors", "method_units"):
                self.assertIsNone(db.execute(f"SELECT 1 FROM {legacy}").fetchone())

    def test_legacy_client_can_rebuild_without_reading_binary64_as_binary32(self):
        row = self.record("item")
        load_units(self.store, self.room, "v", ["item"])
        save_vectors(self.store, self.room, "v", [(row, (0.0, 1.0))])
        raw = struct.pack("<2f", 1, 0)
        with self.store._write() as db:
            # Both previous releases probe this namespace and rebuild on a miss.
            self.assertIsNone(db.execute("SELECT vector FROM method_vectors WHERE encoder='v'").fetchone())
            db.execute("INSERT OR REPLACE INTO method_vectors VALUES(?,?,?,?)",
                       (self.room.key, "item", "v", raw))
            self.assertIsNone(db.execute("SELECT 1 FROM method_units_f64").fetchone())
        self.assertEqual(tuple(load_units(self.store, self.room, "v", ["item"])["item"]), (1, 0))
        with closing(self.store._connect()) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM method_vectors").fetchone())
            self.assertEqual(db.execute("SELECT unit FROM method_units_f64").fetchone()[0], _pack_unit(raw))

    def test_lazy_upgrade_only_reads_and_clears_the_requesting_scope(self):
        other = Scope("another tenant", "bot", "person", "room")
        row = self.record("shared-id")
        self.store.record_event(other, **row)
        raw = struct.pack("<2f", 0.6, 0.8)
        with self.store._write() as db:
            db.execute("""CREATE TABLE method_vectors(scope TEXT,event_id TEXT,encoder TEXT,vector BLOB,
                PRIMARY KEY(scope,event_id))""")
            db.execute("""CREATE TABLE method_units(scope TEXT,event_id TEXT,encoder TEXT,unit BLOB NOT NULL,
                PRIMARY KEY(scope,event_id)) WITHOUT ROWID""")
            db.executemany("INSERT INTO method_vectors VALUES(?,?,?,?)",
                           [(self.room.key, "shared-id", "v", raw), (other.key, "shared-id", "v", b"broken")])
            db.execute("INSERT INTO method_units VALUES(?,?,?,?)", (self.room.key, "shared-id", "v", _pack_unit(raw)))
        load_units(self.store, self.room, "v", ["shared-id"])
        save_vectors(self.store, self.room, "v", [(row, (1, 0))])
        with self.store._write() as db:
            self.assertEqual(dict(db.execute("SELECT scope,vector FROM method_vectors")), {other.key: b"broken"})
            self.assertEqual(dict(db.execute("SELECT scope,unit FROM method_units_f64")),
                             {self.room.key: struct.pack("<2d", 1, 0)})
            db.execute("UPDATE method_vectors SET vector=? WHERE scope=?", (raw, other.key))
            db.execute("INSERT INTO method_units VALUES(?,?,?,?)", (other.key, "shared-id", "v", _pack_unit(raw)))
        load_units(self.store, self.room, "v", ["shared-id"])
        with closing(self.store._connect()) as db:
            self.assertEqual(dict(db.execute("SELECT scope,unit FROM method_units")), {other.key: _pack_unit(raw)})
        with patch("memory_framework.hybrid_cache._pack_unit", side_effect=AssertionError("renormalized")):
            units = load_units(self.store, other, "v", ["shared-id"])
        self.assertEqual(tuple(units["shared-id"]), struct.unpack("<2d", _pack_unit(raw)))

    def test_switch_encoder_discards_obsolete_normalized_material(self):
        row = self.record("item")
        load_units(self.store, self.room, "previous", ["item"])
        save_vectors(self.store, self.room, "previous", [(row, (0.0, 1.0))])
        save_vectors(self.store, self.room, "current", [(row, (1.0, 0.0))])
        self.assertEqual(load_units(self.store, self.room, "previous", ["item"]), {})
        with closing(self.store._connect()) as db, db:
            self.assertEqual([x[0] for x in db.execute("SELECT encoder FROM method_units_f64")], ["current"])
            db.execute("DELETE FROM events WHERE event_id='item'")
            self.assertIsNone(db.execute("SELECT 1 FROM method_units_f64").fetchone())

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
                for table in ("method_vectors", "method_units_f64"):
                    self.assertIsNone(db.execute(f"SELECT 1 FROM {table} WHERE event_id=?", (key,)).fetchone())
            save_vectors(self.store, self.room, "v1", [(row, (0.6, 0.8))])
            self.assertEqual(load_units(self.store, self.room, "v1", [key]), {})
