import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from memory_framework import HybridRecall, MemoryBridge, MemoryStore, Scope
from memory_framework.hybrid_cache import load_units


RELAY = "We rehearsed the baton handoff before running the full relay."
KEYBOARD = "The keyboard has a fresh coat of paint."
WAGON = "We brushed new lacquer onto the garden wagon after removing the dirt."
METHOD = "derived-only: isolate the transition and restore normal speed"
SURFACE = "derived-only: repaint the object"
NOW = "2020-04-07T12:00:00Z"


class TinyProvider:
    version = "test-encoder-v1"

    def __init__(self):
        self.described = []
        self.routes = []
        self.lexical_weight = 0.0
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()

    async def describe(self, text):
        self.described.append(text)
        self.started.set()
        await self.release.wait()
        summary = {RELAY: METHOD, KEYBOARD: SURFACE, WAGON: SURFACE}.get(text)
        return {"summary": summary, "quote": text} if summary else None

    async def embed(self, texts):
        return [{METHOD: (1.0, 0.0), SURFACE: (0.0, 1.0)}[text] for text in texts]

    async def query(self, question, context, task, literal_query):
        return METHOD

    async def weight(self, question, context, task, literal_query, semantic_query, lexical, semantic):
        self.routes.append(([r["id"] for r in lexical], [r["id"] for r in semantic]))
        return self.lexical_weight


class HybridRecallTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "history.sqlite3"
        self.store = MemoryStore(self.path)
        self.room = Scope("test", "guide", "mei", "room")
        self.provider = TinyProvider()
        self.engine = HybridRecall(self.provider)
        self.addAsyncCleanup(self.engine.aclose)

    def record(self, key, text, *, scope=None, at="2020-04-01T12:00:00Z", kind="user_message"):
        return self.store.record_event(scope or self.room, event_id=key, kind=kind, text=text, occurred_at=at)

    async def search(self, **opts):
        return await self.engine.search(self.store, self.room, "How can we practice the keyboard change?",
                                        task="transfer", literal_query="keyboard", route_limit=1, **opts)

    async def test_kana_only_original_can_be_recalled_without_a_method(self):
        self.record("greeting", "おはよう")
        result = await self.engine.search(self.store, self.room, "覚えてる？", task="recall", literal_query="おはよう")
        self.assertEqual([r["id"] for r in result["ranked"]], ["greeting"])
        self.assertEqual(result["semantic"], [])

    async def test_dynamic_weight_uses_both_actual_routes_and_ignores_zero_weight_route(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        # Structured importance has a different job: even a maximum weight cannot turn
        # the keyword-only object into a matching method.
        saved = self.store.propose(self.room, {
            "proposal_id": "remember-paint", "operation": "add", "kind": "fact",
            "subject": "keyboard", "predicate": "surface", "value": "paint", "weight": 100,
            "evidence_ids": ["keyboard"],
        }, event_id="keyboard", approved=True)
        self.assertEqual(saved["status"], "applied")
        methods = await self.search()
        self.assertEqual(self.provider.routes, [(["keyboard"], ["relay"])])
        self.assertEqual([r["id"] for r in methods["ranked"]], ["relay"])
        self.assertEqual(methods["ranked"][0]["text"], RELAY)
        self.provider.lexical_weight = 1.0
        words = await self.search()
        self.assertEqual([r["id"] for r in words["ranked"]], ["keyboard"])

    async def test_direct_review_returns_independent_candidates_without_marking_them_seen(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        self.record("other", KEYBOARD, scope=Scope("test", "guide", "unrelated", "room"))
        self.record("future", RELAY, at="2020-05-01T12:00:00Z")
        self.record("question", "Have we tried this keyboard change?", at=NOW)
        routed = []
        bridge = MemoryBridge(self.store)
        sources = await bridge.acall_tool(self.room, "question", "memory_recall", {
            "intent": "evidence", "query": "keyboard", "limit": 16}, retriever=self.engine,
            for_review="direct", task="transfer", on_route=routed.append)
        self.assertEqual([row["event_id"] for row in sources], ["keyboard", "relay"])
        self.assertEqual(routed, [])
        self.assertEqual(self.provider.routes, [])
        result = await self.search(candidates_only=True, as_of=NOW, exclude_event_id="question")
        self.assertNotIn("lexical_weight", result)
        self.assertNotIn("ranked", result)
        self.assertEqual([row["id"] for row in result["review_candidates"]], ["keyboard", "relay"])

    async def test_reopening_reuses_vectors_and_negative_cache_without_saving_model_text(self):
        self.record("relay", RELAY)
        self.record("greeting", "hello")
        await self.search()
        with closing(sqlite3.connect(self.path)) as db:
            blobs = dict(db.execute("SELECT event_id,unit FROM method_units_f64"))
            self.assertEqual(set(blobs), {"relay", "greeting"})
            self.assertIsInstance(blobs["relay"], bytes)
            self.assertIsNone(blobs["greeting"])
            self.assertNotIn(METHOD, "\n".join(db.iterdump()))
        provider = TinyProvider()
        engine = HybridRecall(provider)
        self.addAsyncCleanup(engine.aclose)
        result = await engine.search(MemoryStore(self.path), self.room, "keyboard", task="transfer",
                                     literal_query="keyboard", route_limit=1)
        self.assertEqual(provider.described, [])
        self.assertEqual(result["ranked"][0]["id"], "relay")

    async def test_old_event_uses_its_stored_vector_and_excludes_itself(self):
        self.record("anchor", KEYBOARD)
        self.record("different-topic", WAGON)
        self.record("usual-query-result", RELAY)
        await self.search()

        async def unexpected_call(*args):
            self.fail("An indexed anchor and its neighbours must reuse their stored vectors")

        self.provider.query = self.provider.embed = self.provider.describe = unexpected_call
        result = await self.search(anchor_event_id="anchor")
        self.assertEqual(result["ranked"][0]["id"], "different-topic")
        self.assertEqual([r["id"] for r in result["semantic"]], ["different-topic"])
        self.assertNotIn("anchor", [r["id"] for r in result["review_candidates"]])
        other_room = Scope("test", "guide", "mei", "other")
        self.record("foreign-anchor", WAGON, scope=other_room)
        for unavailable in ("foreign-anchor", "missing"):
            with self.subTest(anchor=unavailable), self.assertRaisesRegex(ValueError, "anchor"):
                await self.search(anchor_event_id=unavailable)

    async def test_review_union_preserves_zero_weight_lane_and_only_routes_visible_hits(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        self.record("greeting", "Just saying hello.")
        presentations = []
        result = await self.search(on_route=presentations.append)
        self.assertEqual(result["lexical_weight"], 0.0)
        self.assertEqual([r["id"] for r in result["ranked"]], ["relay"])
        self.assertEqual(result["review_candidates"], [
            {"id": "relay", "text": RELAY}, {"id": "keyboard", "text": KEYBOARD},
        ])
        self.assertEqual(presentations, [["keyboard", "relay"]])
        self.assertEqual(self.provider.routes, [(["keyboard"], ["relay"])])
        await self.engine.search(self.store, self.room, "which method?", literal_query="unmatched",
                                 task="transfer", on_route=presentations.append)
        self.assertEqual(len(presentations), 1)  # Only one lane had hits; no routing call.

    async def test_forget_during_embedding_cannot_resurrect_a_source_or_its_vector(self):
        self.record("relay", RELAY)
        self.record("command", "remove the entry", kind="tool_result")
        saved = self.store.propose(self.room, {
            "operation": "add", "kind": "fact", "subject": "relay", "predicate": "rehearsed",
            "value": "handoff", "proposal_id": "save", "evidence_ids": ["relay"],
        }, event_id="relay", approved=True)
        self.provider.release.clear()
        pending = asyncio.create_task(self.search())
        try:
            await asyncio.wait_for(self.provider.started.wait(), 5)
            result = self.store.propose(self.room, {
                "operation": "forget", "proposal_id": "delete", "base_version": saved["version"],
                "memory_id": saved["memory_id"], "evidence_ids": ["command"],
            }, event_id="command", approved=True)
            self.assertEqual(result["status"], "applied")
        finally:
            self.provider.release.set()
        retrieved = await asyncio.wait_for(pending, 5)
        self.assertEqual(retrieved["ranked"], [])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM method_units_f64").fetchone()[0], 0)

    async def test_bridge_only_ranks_originals_visible_to_the_turn(self):
        self.record("source", RELAY)
        other_room = Scope("test", "guide", "mei", "other")
        self.record("source", "a different room with the same event ID", scope=other_room)
        self.record("future", "an event after the turn", at="2020-05-01T00:00:00Z")
        self.record("assistant", "an assistant suggestion", kind="assistant_message")
        self.record("current", "How can we practice the keyboard jump?", at=NOW)
        bridge = MemoryBridge(self.store)
        result = await bridge.acall_tool(self.room, "current", "memory_recall", {
            "query": "keyboard", "intent": "evidence", "as_of": "2050-01-01T00:00:00Z",
        }, retriever=self.engine, task="transfer")
        self.assertEqual(result, [self.store.get_event(self.room, "source")])
        self.assertEqual(self.provider.described, [RELAY])

    async def test_forget_while_weighting_removes_existing_vector_and_wins_over_stale_vote(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        self.record("command", "forget the relay", kind="tool_result")
        saved = self.store.propose(self.room, {
            "operation": "add", "kind": "fact", "subject": "sport", "predicate": "practice", "value": "relay",
            "proposal_id": "remember", "evidence_ids": ["relay"],
        }, event_id="relay", approved=True)

        async def weight(question, context, task, literal_query, semantic_query, lexical, semantic):
            self.assertEqual([row["id"] for row in semantic], ["relay"])
            with closing(sqlite3.connect(self.path)) as db:
                self.assertIsNotNone(db.execute("SELECT unit FROM method_units_f64 WHERE event_id='relay'").fetchone())
            result = self.store.propose(self.room, {
                "operation": "forget", "proposal_id": "forget", "base_version": saved["version"],
                "memory_id": saved["memory_id"], "evidence_ids": ["command"],
            }, event_id="command", approved=True)
            self.assertEqual(result["status"], "applied")
            return 0.0

        self.provider.weight = weight
        result = await self.search()
        self.assertNotIn("relay", [row["id"] for row in result["ranked"]])
        self.assertEqual(result["semantic"], [])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertIsNone(db.execute("SELECT unit FROM method_units_f64 WHERE event_id='relay'").fetchone())

    async def test_cold_budget_returns_lexical_then_finishes_the_same_background_index(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        self.provider.release.clear()
        try:
            first = await asyncio.wait_for(self.search(index_wait=0), 5)
            self.assertFalse(first["complete"])
            self.assertEqual(first["indexed"], 0)
            self.assertEqual([r["id"] for r in first["ranked"]], ["keyboard"])
        finally:
            self.provider.release.set()
        warm = await asyncio.wait_for(self.search(), 5)
        self.assertTrue(warm["complete"])
        self.assertEqual([r["id"] for r in warm["ranked"]], ["relay"])
        self.assertCountEqual(self.provider.described, [KEYBOARD, RELAY])

    async def test_partial_cold_build_retries_only_the_unfinished_batch(self):
        for i in range(8):
            self.record(f"r{i}", RELAY)
        embed = self.provider.embed
        batch_sizes = []

        async def fail_second_batch(texts):
            batch_sizes.append(len(texts))
            if len(batch_sizes) == 2:
                raise RuntimeError("interrupted second batch")
            return await embed(texts)

        self.provider.embed = fail_second_batch
        with self.assertRaisesRegex(RuntimeError, "interrupted second batch"):
            await self.search()
        self.assertEqual(batch_sizes, [4, 4])
        self.provider.embed = embed
        self.provider.described.clear()
        result = await self.search()
        self.assertEqual(result["indexed"], 8)
        self.assertEqual(self.provider.described, [RELAY] * 4)

    async def test_forget_between_provider_batches_wins_at_commit(self):
        for i in range(8):
            self.record(f"r{i}", RELAY)
        self.record("command", "forget it", kind="tool_result")
        memory = self.store.propose(self.room, {
            "operation": "add", "kind": "fact", "subject": "relay", "predicate": "rehearsed",
            "value": "handoff", "proposal_id": "save", "evidence_ids": ["r0"],
        }, event_id="r0", approved=True)
        embed = self.provider.embed
        calls = 0

        async def forget_on_second_batch(texts):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.store.propose(self.room, {
                    "operation": "forget", "proposal_id": "delete", "memory_id": memory["memory_id"],
                    "base_version": memory["version"], "evidence_ids": ["command"],
                }, event_id="command", approved=True)
            return await embed(texts)

        self.provider.embed = forget_on_second_batch
        result = await self.search()
        self.assertEqual(result["indexed"], 7)
        self.assertEqual(load_units(self.store, self.room, self.provider.version, ["r0"]), {})

    async def test_provider_failure_is_visible_and_does_not_store_a_negative_cache_entry(self):
        self.record("relay", RELAY)

        async def unavailable(text):
            raise RuntimeError("encoder transport unavailable")

        self.provider.describe = unavailable
        with self.assertRaisesRegex(RuntimeError, "encoder transport unavailable"):
            await self.search()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM method_units_f64").fetchone()[0], 0)
