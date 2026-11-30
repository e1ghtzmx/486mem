"""A rebuildable method-vector cache, inside the evidence store's privacy boundary."""

from contextlib import closing
import math
import struct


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
"""


def load_vectors(store, scope, version, ids):
    with closing(store._connect()) as db:
        db.executescript(VECTOR_SCHEMA)
        cached = {}
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            marks = ",".join("?" for _ in batch)
            for key, blob in db.execute(
                f"SELECT event_id, vector FROM method_vectors WHERE scope=? AND encoder=? AND event_id IN ({marks})",
                (scope.key, version, *batch),
            ):
                cached[key] = None if blob is None else struct.unpack(f"<{len(blob) // 4}f", blob)
        return cached


def live_batch(store, scope, rows):
    """Discard snapshots erased or edited while waiting to be described."""
    marks = ",".join("?" for _ in rows)
    with closing(store._connect()) as db:
        originals = dict(db.execute(
            f"SELECT event_id,text FROM events WHERE scope=? AND redacted=0 AND event_id IN ({marks})",
            (scope.key, *(row["event_id"] for row in rows)),
        ))
    return [row for row in rows if originals.get(row["event_id"]) == row["text"]]


def save_vectors(store, scope, version, items):
    with store._write() as db:
        for row, vector in items:
            blob = None
            if vector is not None:
                if not len(vector) or not math.isfinite(norm := math.hypot(*vector)) or not norm:
                    raise ValueError("Expected a finite nonzero method vector")
                blob = struct.pack(f"<{len(vector)}f", *(item / norm for item in vector))
            # A deletion or edit while the model ran must win over this write.
            db.execute("""INSERT OR REPLACE INTO method_vectors(scope,event_id,encoder,vector)
                          SELECT scope,event_id,?,? FROM events
                          WHERE scope=? AND event_id=? AND redacted=0 AND text=?""",
                       (version, blob, scope.key, row["event_id"], row["text"]))
