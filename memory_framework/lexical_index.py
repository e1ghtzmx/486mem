"""Incremental postings for exact BM25 on a turn's visible dialogue corpus."""

from collections import Counter, defaultdict
import hashlib
from heapq import nsmallest
from itertools import groupby
import math

from .hybrid_rank import BM25_B, BM25_K1, _tokens


# The dirty queue also covers writes from an older process or a direct SQL edit.
# Invalidation erases derived terms in the same transaction as the source change.
_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS lexical_documents (
    scope TEXT NOT NULL, event_id TEXT NOT NULL, kind TEXT NOT NULL, occurred_at TEXT NOT NULL,
    token_count INTEGER NOT NULL, text_digest BLOB NOT NULL, PRIMARY KEY(scope, event_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lexical_time ON lexical_documents(scope, occurred_at DESC, event_id);
CREATE TABLE IF NOT EXISTS lexical_postings (
    scope TEXT NOT NULL, term TEXT NOT NULL, event_id TEXT NOT NULL, frequency INTEGER NOT NULL,
    PRIMARY KEY(scope, term, event_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lexical_by_event ON lexical_postings(scope, event_id);
CREATE TABLE IF NOT EXISTS lexical_dirty (
    scope TEXT NOT NULL, event_id TEXT NOT NULL, PRIMARY KEY(scope, event_id)
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS lexical_insert AFTER INSERT ON events BEGIN
    DELETE FROM lexical_documents WHERE scope=NEW.scope AND event_id=NEW.event_id;
    DELETE FROM lexical_dirty WHERE scope=NEW.scope AND event_id=NEW.event_id;
    INSERT INTO lexical_dirty SELECT NEW.scope, NEW.event_id
        WHERE NEW.redacted=0 AND NEW.kind IN ('user_message','assistant_message');
END;
CREATE TRIGGER IF NOT EXISTS lexical_document_delete AFTER DELETE ON lexical_documents BEGIN
    DELETE FROM lexical_postings WHERE scope=OLD.scope AND event_id=OLD.event_id;
END;
CREATE TRIGGER IF NOT EXISTS lexical_delete AFTER DELETE ON events BEGIN
    DELETE FROM lexical_documents WHERE scope=OLD.scope AND event_id=OLD.event_id;
    DELETE FROM lexical_dirty WHERE scope=OLD.scope AND event_id=OLD.event_id;
END;
CREATE TRIGGER IF NOT EXISTS lexical_edit AFTER UPDATE OF scope,event_id,kind,occurred_at,text,redacted ON events
WHEN OLD.scope!=NEW.scope OR OLD.event_id!=NEW.event_id OR OLD.kind!=NEW.kind OR
     OLD.occurred_at!=NEW.occurred_at OR OLD.text!=NEW.text OR OLD.redacted!=NEW.redacted BEGIN
    DELETE FROM lexical_documents WHERE scope=OLD.scope AND event_id=OLD.event_id;
    DELETE FROM lexical_dirty WHERE scope=OLD.scope AND event_id=OLD.event_id;
    INSERT OR IGNORE INTO lexical_dirty SELECT NEW.scope, NEW.event_id
        WHERE NEW.redacted=0 AND NEW.kind IN ('user_message','assistant_message');
END;
INSERT OR IGNORE INTO lexical_dirty SELECT e.scope,e.event_id FROM events e
    WHERE e.redacted=0 AND e.kind IN ('user_message','assistant_message') AND NOT EXISTS
    (SELECT 1 FROM lexical_documents d WHERE d.scope=e.scope AND d.event_id=e.event_id);
COMMIT;
"""


def install(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='lexical_documents'").fetchone() is None:
        db.executescript(_SCHEMA)


def index_event(db, scope, event_id, kind, occurred_at, text):
    if kind not in ("user_message", "assistant_message"):
        return
    if text.strip():
        counts = Counter(_tokens(text))
        db.execute("INSERT INTO lexical_documents VALUES(?,?,?,?,?,?)",
                   (scope, event_id, kind, occurred_at, sum(counts.values()), hashlib.sha256(text.encode()).digest()))
        db.executemany("INSERT INTO lexical_postings VALUES(?,?,?,?)",
                       ((scope, term, event_id, n) for term, n in counts.items()))
    db.execute("DELETE FROM lexical_dirty WHERE scope=? AND event_id=?", (scope, event_id))


def begin_snapshot(db, scope):
    db.execute("BEGIN")
    if db.execute("SELECT 1 FROM lexical_dirty WHERE scope=? LIMIT 1", (scope,)).fetchone() is None:
        return
    # Acquire the write lock before reading pending originals. Re-read the queue
    # because a concurrent writer may already have indexed or removed the event.
    db.rollback()
    db.execute("BEGIN IMMEDIATE")
    while True:
        rows = db.execute("""
            SELECT e.event_id,e.kind,e.occurred_at,e.text FROM lexical_dirty q
            JOIN events e USING(scope,event_id) WHERE q.scope=? LIMIT 128
        """, (scope,)).fetchall()
        if not rows:
            break
        for row in rows:
            index_event(db, scope, *row)


def ranked_snapshot(db, scope, query, *, limit, since, cutoff, kinds, exclude_event_id, restricted, anchor_event_id):
    """Read headers and matching postings only. Return visible IDs and the lexical winners' actual text."""
    if not isinstance(query, str):
        raise ValueError("Expected a query string")
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("Expected a result limit from 1 to 20")
    kinds = tuple(dict.fromkeys(kinds))
    marks = ",".join("?" for _ in kinds)
    rows = db.execute(f"""
        SELECT event_id,token_count,text_digest FROM lexical_documents
        WHERE scope=? AND occurred_at<=? AND occurred_at>=COALESCE(?,occurred_at)
          AND kind IN ({marks}) ORDER BY occurred_at DESC,event_id
    """, (scope, cutoff, since, *kinds))
    visible, lengths = {}, {}
    for event_id, length, digest in rows:
        if event_id not in restricted and event_id != exclude_event_id:
            visible[event_id] = digest
            if event_id != anchor_event_id:
                lengths[event_id] = length

    total_length = sum(lengths.values())
    terms = sorted(set(_tokens(query)))
    if not total_length or not terms:
        return visible, []
    count = len(lengths)
    average = total_length / count
    parts = defaultdict(list)
    # Preserve the reference ranker's term order and floating-point arithmetic.
    for start in range(0, len(terms), 400):
        batch = terms[start:start + 400]
        marks = ",".join("?" for _ in batch)
        rows = db.execute(f"""SELECT term,event_id,frequency FROM lexical_postings
            WHERE scope=? AND term IN ({marks}) ORDER BY term,event_id""", (scope, *batch))
        for _, group in groupby(rows, key=lambda row: row[0]):
            hits = [(event_id, tf) for _, event_id, tf in group if event_id in lengths]
            df = len(hits)
            idf = math.log1p((count - df + 0.5) / (df + 0.5))
            for event_id, tf in hits:
                norm = BM25_K1 * (1 - BM25_B + BM25_B * lengths[event_id] / average)
                parts[event_id].append(idf * tf * (BM25_K1 + 1) / (tf + norm))
    best = nsmallest(limit, ((-math.fsum(values), key) for key, values in parts.items()))
    if not best:
        return visible, []
    marks = ",".join("?" for _ in best)
    texts = dict(db.execute(f"SELECT event_id,text FROM events WHERE scope=? AND event_id IN ({marks})",
                            (scope, *(key for _, key in best))))
    return visible, [{"id": key, "score": -negative, "text": texts[key]} for negative, key in best]
