"""A rebuildable method-vector cache, inside the evidence store's privacy boundary."""

from contextlib import closing
import hashlib
import math
import struct
import sys


def _pack_unit(blob):
    # Ranking historically normalizes *after* the first rounding to binary32.
    values = struct.unpack(f"<{len(blob) // 4}f", blob)
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError("Expected a finite nonzero method vector")
    return struct.pack(f"<{len(values)}d", *(value / norm for value in values))


def _unit_view(blob):
    if sys.byteorder == "little":
        return memoryview(blob).cast("d")
    return struct.unpack(f"<{len(blob) // 8}d", blob)


def _has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()


def _install(db):
    db.execute("""CREATE TABLE method_units_f64 (
        scope TEXT NOT NULL, event_id TEXT NOT NULL, encoder TEXT NOT NULL, unit BLOB,
        PRIMARY KEY(scope,event_id)) WITHOUT ROWID""")
    # Old binaries can open this file. Their own table remains an empty f32
    # inbox; they cannot mistake a compact unit for twice as many floats.
    db.execute("""CREATE TABLE IF NOT EXISTS method_vectors (
        scope TEXT NOT NULL, event_id TEXT NOT NULL, encoder TEXT NOT NULL, vector BLOB,
        PRIMARY KEY(scope,event_id)) WITHOUT ROWID""")
    for name, event, source in (
        ("invalidate_method_vector", "UPDATE OF text,redacted ON events "
         "WHEN OLD.text != NEW.text OR NEW.redacted != 0", "OLD"),
        ("delete_method_vector", "DELETE ON events", "OLD"),
        ("replace_method_source", "INSERT ON events", "NEW"),
    ):
        db.execute(f"DROP TRIGGER IF EXISTS {name}")
        db.execute(f"""CREATE TRIGGER {name} AFTER {event} BEGIN
            DELETE FROM method_units_f64 WHERE scope={source}.scope AND event_id={source}.event_id;
            DELETE FROM method_vectors WHERE scope={source}.scope AND event_id={source}.event_id;
            END""")
    for action in ("INSERT", "UPDATE"):
        db.execute(f"""CREATE TRIGGER compact_on_legacy_{action} AFTER {action} ON method_vectors BEGIN
            DELETE FROM method_units_f64 WHERE scope=NEW.scope AND event_id=NEW.event_id;
            END""")


def _has_legacy(db, scope_key):
    return db.execute("SELECT 1 FROM method_vectors WHERE scope=? LIMIT 1", (scope_key,)).fetchone()


def _adopt_legacy(db, scope_key):
    """Drain this scope's old caches under the writer lock, without re-embedding."""
    if not _has_legacy(db, scope_key):
        return
    db.create_function("pack_legacy_unit", 1, _pack_unit)
    has_units = _has_table(db, "method_units")
    join = "LEFT JOIN method_units u USING(scope,event_id,encoder)" if has_units else ""
    unit = "coalesce(u.unit,pack_legacy_unit(v.vector))" if has_units else "pack_legacy_unit(v.vector)"
    db.execute(f"""INSERT OR REPLACE INTO method_units_f64(scope,event_id,encoder,unit)
        SELECT v.scope,v.event_id,v.encoder,CASE WHEN v.vector IS NOT NULL THEN {unit} END
        FROM method_vectors v {join}
        JOIN events e ON e.scope=v.scope AND e.event_id=v.event_id AND e.redacted=0
        WHERE v.scope=?""", (scope_key,))
    db.execute("DELETE FROM method_vectors WHERE scope=?", (scope_key,))
    if has_units:
        db.execute("DELETE FROM method_units WHERE scope=?", (scope_key,))


def load_units(store, scope, version, ids):
    with closing(store._connect()) as db, db:
        # Large BLOBs live on overflow pages. SQLite can read those pages
        # directly without a process cache or retaining vectors between turns.
        if len(ids) >= 128:
            db.execute("PRAGMA mmap_size=67108864")
        db.execute("BEGIN")
        if not _has_table(db, "method_units_f64") or _has_legacy(db, scope.key):
            # Release the read snapshot before competing for the write lock.
            # Another opener, a downgrade or an erasure may have won in between.
            db.rollback()
            db.execute("BEGIN IMMEDIATE")
            if not _has_table(db, "method_units_f64"):
                _install(db)
            _adopt_legacy(db, scope.key)
        cached = {}
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            marks = ",".join("?" for _ in batch)
            for key, unit in db.execute(
                f"""SELECT event_id,unit FROM method_units_f64
                    WHERE scope=? AND encoder=? AND event_id IN ({marks})""",
                (scope.key, version, *batch),
            ):
                cached[key] = None if unit is None else _unit_view(unit)
    return cached


def live_batch(store, scope, ids, fingerprints, visibility):
    rows = store.read_evidence(scope, ids, **visibility)
    return [row for row in rows
            if hashlib.sha256(row["text"].encode()).digest() == fingerprints[row["event_id"]]]


def save_vectors(store, scope, version, items):
    rows = []
    for row, vector in items:
        unit = None
        if vector is not None:
            norm = math.hypot(*vector)
            if not norm or not math.isfinite(norm):
                raise ValueError("Expected a finite nonzero method vector")
            unit = _pack_unit(struct.pack(f"<{len(vector)}f", *(value / norm for value in vector)))
        rows.append((version, unit, scope.key, row["event_id"], row["text"]))
    with store._write() as db:
        # A legacy writer may have reopened the file since our read snapshot.
        _adopt_legacy(db, scope.key)
        db.executemany("""INSERT OR REPLACE INTO method_units_f64(scope,event_id,encoder,unit)
            SELECT scope,event_id,?,? FROM events
            WHERE scope=? AND event_id=? AND redacted=0 AND text=?""", rows)
