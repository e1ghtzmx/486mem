"""A rebuildable method-vector cache, inside the evidence store's privacy boundary."""

from contextlib import closing
import hashlib
import math
import struct
import sys

from .hybrid_rank import _unit


VECTOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS method_vectors (
    scope TEXT NOT NULL, event_id TEXT NOT NULL, encoder TEXT NOT NULL, vector BLOB,
    PRIMARY KEY(scope, event_id)
);
CREATE TRIGGER IF NOT EXISTS invalidate_method_vector AFTER UPDATE OF text,redacted ON events
WHEN OLD.text != NEW.text OR NEW.redacted != 0
BEGIN DELETE FROM method_vectors WHERE scope=OLD.scope AND event_id=OLD.event_id; END;
CREATE TRIGGER IF NOT EXISTS delete_method_vector AFTER DELETE ON events
BEGIN DELETE FROM method_vectors WHERE scope=OLD.scope AND event_id=OLD.event_id; END;
CREATE TRIGGER IF NOT EXISTS replace_method_source AFTER INSERT ON events
BEGIN DELETE FROM method_vectors WHERE scope=NEW.scope AND event_id=NEW.event_id; END;
CREATE TABLE IF NOT EXISTS method_units (
    scope TEXT NOT NULL, event_id TEXT NOT NULL, encoder TEXT NOT NULL, unit BLOB NOT NULL,
    PRIMARY KEY(scope, event_id)
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS unit_on_vector_insert AFTER INSERT ON method_vectors
BEGIN DELETE FROM method_units WHERE scope=NEW.scope AND event_id=NEW.event_id; END;
CREATE TRIGGER IF NOT EXISTS unit_on_vector_update AFTER UPDATE ON method_vectors
BEGIN DELETE FROM method_units WHERE scope=OLD.scope AND event_id=OLD.event_id; END;
CREATE TRIGGER IF NOT EXISTS unit_on_vector_delete AFTER DELETE ON method_vectors
BEGIN DELETE FROM method_units WHERE scope=OLD.scope AND event_id=OLD.event_id; END;
"""


def _pack_unit(blob):
    # The exact reference compares normalized, *quantized* source vectors.
    # Keep its binary64 components, including for an anchor used as the query.
    values = struct.unpack(f"<{len(blob) // 4}f", blob)
    return struct.pack(f"<{len(values)}d", *_unit(values))


def _unit_view(blob):
    if sys.byteorder == "little":
        return memoryview(blob).cast("d")
    return struct.unpack(f"<{len(blob) // 8}d", blob)


def load_units(store, scope, version, ids):
    legacy = []
    with closing(store._connect()) as db:
        db.executescript(VECTOR_SCHEMA)
        db.execute("BEGIN")
        cached = {}
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            marks = ",".join("?" for _ in batch)
            for key, unit, old in db.execute(
                f"""SELECT v.event_id, u.unit, CASE WHEN u.unit IS NULL THEN v.vector END
                    FROM method_vectors v LEFT JOIN method_units u USING (scope,event_id,encoder)
                    WHERE v.scope=? AND v.encoder=? AND v.event_id IN ({marks})""",
                (scope.key, version, *batch),
            ):
                if unit is None and old is not None:
                    unit = _pack_unit(old)
                    legacy.append((unit, scope.key, key, version, old))
                cached[key] = None if unit is None else _unit_view(unit)
    if legacy:
        # Only upgrade the exact bytes we read. An intervening erasure or a
        # different encoder must win; a valid legacy vector needs no provider call.
        with store._write() as db:
            db.executemany("""INSERT OR IGNORE INTO method_units(scope,event_id,encoder,unit)
                              SELECT scope,event_id,encoder,? FROM method_vectors
                              WHERE scope=? AND event_id=? AND encoder=? AND vector=?""", legacy)
    return cached


def live_batch(store, scope, ids, fingerprints, visibility):
    rows = store.read_evidence(scope, ids, **visibility)
    return [row for row in rows
            if hashlib.sha256(row["text"].encode()).digest() == fingerprints[row["event_id"]]]


def save_vectors(store, scope, version, items):
    with store._write() as db:
        for row, vector in items:
            blob = None
            if vector is not None:
                if not len(vector) or not math.isfinite(norm := math.hypot(*vector)) or not norm:
                    raise ValueError("Expected a finite nonzero method vector")
                blob = struct.pack(f"<{len(vector)}f", *(item / norm for item in vector))
            # A deletion or edit while the model ran must win over this write.
            written = db.execute("""INSERT OR REPLACE INTO method_vectors(scope,event_id,encoder,vector)
                          SELECT scope,event_id,?,? FROM events
                          WHERE scope=? AND event_id=? AND redacted=0 AND text=?""",
                       (version, blob, scope.key, row["event_id"], row["text"]))
            if written.rowcount and blob is not None:
                db.execute("INSERT INTO method_units(scope,event_id,encoder,unit) VALUES(?,?,?,?)",
                           (scope.key, row["event_id"], version, _pack_unit(blob)))
