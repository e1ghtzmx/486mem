from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryStore, Scope


class RecallSourceTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(Path(self.enterContext(TemporaryDirectory())) / "memory.sqlite3")
        self.room = Scope("project", "guide", "mina", "room")
        self.other = Scope("project", "guide", "mina", "another-room")

    def record(self, event_id, second, *, kind="user_message", scope=None, text=None, metadata=None):
        return self.store.record_event(scope or self.room, event_id=event_id, kind=kind,
                                       text=event_id if text is None else text,
                                       occurred_at=f"2020-01-01T00:00:{second:02d}+00:00", metadata=metadata)

    def ids(self, **options):
        return [row["event_id"] for row in self.store.iter_recall_sources(self.room, **options)]

    def test_semantic_search_can_enumerate_beyond_lexical_hits_and_respects_room_and_time(self):
        self.record("old", 0, text="Step back and ask a second person to read the decision aloud.")
        self.record("old", 0, scope=self.other, text="private in the other room")
        for i in range(1, 32):
            self.record(f"later-{i}", i)
        self.record("assistant", 32, kind="assistant_message")
        self.record("policy", 32, kind="feedback")
        self.record("now", 33)
        all_rows = list(self.store.iter_recall_sources(self.room, exclude_event_id="now"))
        self.assertEqual(len(all_rows), 33)
        self.assertEqual(all_rows[0]["event_id"], "assistant")
        self.assertEqual(all_rows[-1]["text"], "Step back and ask a second person to read the decision aloud.")
        self.assertEqual(self.ids(since="2020-01-01T00:00:30Z", as_of="2020-01-01T00:00:32Z",
                                  kinds=("user_message",)), ["later-31", "later-30"])

    def test_scan_matches_the_stores_evidence_visibility_at_the_same_cutoff(self):
        first = self.record("first", 2)
        # Temporal stores also enforce ingestion order for late arrivals.
        knowledge = first.get("ingested_at", first["occurred_at"])
        self.record("backdated", 1)
        self.record("future", 3)
        options = {"known_at": knowledge, "as_of": first["occurred_at"]}
        evidence = self.store.recall(self.room, intent="evidence", **options)
        self.assertEqual(self.ids(**options), [row["event_id"] for row in evidence])
        self.assertIn("first", self.ids(**options))
        self.assertNotIn("future", self.ids(**options))

    def test_restriction_and_forgetting_also_protect_derived_sources(self):
        self.record("original", 1)
        self.record("derived", 2, kind="assistant_message", metadata={"used_evidence_ids": ["original"]})
        self.record("control", 3)
        kept = self.store.propose(self.room, {
            "proposal_id": "remember", "operation": "add", "kind": "fact", "subject": "example",
            "predicate": "happened", "value": "original", "evidence_ids": ["original"],
        }, event_id="original", approved=True)
        target = {"memory_id": kept["memory_id"], "evidence_ids": ["control"]}
        restricted = self.store.propose(self.room, {
            **target, "operation": "restrict", "proposal_id": "no-initiative", "base_version": kept["version"],
        }, event_id="control", approved=True)
        self.assertEqual(restricted["status"], "applied")
        self.assertCountEqual(self.ids(), ["original", "derived", "control"])
        self.assertEqual(self.ids(for_initiative=True), ["control"])
        forgotten = self.store.propose(self.room, {
            **target, "operation": "forget", "proposal_id": "forget", "base_version": restricted["version"],
        }, event_id="control", approved=True)
        self.assertEqual(forgotten["status"], "applied")
        self.assertEqual(self.ids(), ["control"])

    def test_shared_evidence_is_enumerated_once_and_survives_a_blocked_forget(self):
        self.record("common", 1)
        self.record("command", 2)
        for subject in ("material", "placement"):
            saved = self.store.propose(self.room, {
                "proposal_id": subject, "operation": "add", "kind": "fact", "subject": subject,
                "predicate": "observed", "value": subject, "evidence_ids": ["common"],
            }, event_id="common", approved=True)
            self.assertEqual(saved["status"], "applied")
        result = self.store.propose(self.room, {
            "proposal_id": "delete-one", "operation": "forget", "memory_id": saved["memory_id"],
            "base_version": saved["version"], "evidence_ids": ["command"],
        }, event_id="command", approved=True)
        self.assertEqual(result["reason_code"], "shared_evidence")
        self.assertEqual(self.ids(exclude_event_id="command"), ["common"])
