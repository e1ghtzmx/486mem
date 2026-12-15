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

    async def test_overlap_fills_only_the_review_pool_without_changing_either_lane(self):
        self.record("top",KEYBOARD)
        self.record("next","Our old keyboard needs cleaning and a replacement cable before the next rehearsal.")
        self.record("other","My keyboard needs cleaning.",scope=Scope("test","guide","mei","other"))
        async def embed(texts):
            return [(0.,1.) for _ in texts]
        self.provider.embed=embed
        opts=dict(anchor_goal="clean the keys",anchor_target="remove dust")
        narrow=await self.search(limit=1,**opts)
        wide=await self.search(limit=2,**opts)
        for key in ("lexical","semantic","ranked"):
            self.assertEqual(narrow[key],wide[key])
            self.assertEqual([r["id"] for r in wide[key]],["top"])
        self.assertEqual(self.provider.routes[-1],(["top"],["top"]))
        self.assertEqual([r["id"] for r in wide["review_candidates"]],["top","next"])
        self.assertNotIn("review_role",wide["review_candidates"][1])

    async def test_repeated_method_leaves_room_for_another_source_without_changing_rank(self):
        for i in range(20):
            self.record(f"r{i:02}",RELAY)
        self.record("different",WAGON)
        self.record("foreign",KEYBOARD,scope=Scope("test","guide","another","room"))
        async def embed(texts):
            return [(1.,0.) if METHOD in text else (0.,1.) for text in texts]
        self.provider.embed = embed
        options=dict(task="transfer",literal_query="relay",anchor_goal=METHOD,anchor_target="compare")
        baseline=await self.engine.search(self.store,self.room,"How to practice?",limit=8,**options)
        offered=await self.engine.search(self.store,self.room,"How to practice?",limit=16,**options)
        for key in ("lexical","semantic","ranked","review_candidates"):
            self.assertEqual(offered[key][:8],baseline[key][:8])
        ids=[r["id"] for r in offered["review_candidates"]]
        self.assertIn("different",ids)
        self.assertNotIn("foreign",ids)
        self.assertEqual(len(set(ids)),len(ids))
        self.assertLessEqual(len(ids),16)

    async def test_only_live_verbatim_suggestions_reach_method_review_without_changing_rank(self):
        self.record("relay", RELAY)
        self.record("keyboard", KEYBOARD)
        self.record("question", "Review the change", at=NOW)
        async def route(*args):
            return {"lexical_weight":0.0, "evidence":[
                {"id":"relay","role":"usable","quote":"rehearsed the baton"},
                {"id":"keyboard","role":"counterexample","quote":"not in this source"},
                {"id":"unseen","role":"counterexample","quote":"wrong scope"}]}
        self.provider.weight_with_evidence = route
        async def encode(texts):
            return [(0.,1.) if t == SURFACE else (1.,0.) for t in texts]
        self.provider.embed = encode
        opts = dict(anchor_goal="practice",anchor_target="restore normal speed")
        result = await self.search(exclude_event_id="question", **opts)
        self.assertEqual([r["id"] for r in result["ranked"]], ["relay"])
        self.assertNotIn("review_role",result["ranked"][0])
        bridge = MemoryBridge(self.store)
        args = {"intent":"evidence","query":"keyboard","limit":16}
        rows = await bridge.acall_tool(self.room, "question", "memory_recall", args,
            retriever=self.engine, for_review=True, task="transfer", **opts)
        self.assertEqual({r["event_id"]:r.get("review_role") for r in rows}, {"relay":"usable","keyboard":None})
        self.assertTrue(all("review_role" not in r for r in self.store.read_evidence(
            self.room,["relay","keyboard"],known_at=NOW)))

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

    async def test_anchor_and_current_goal_form_one_direction_without_reencoding_the_archive(self):
        from memory_framework.hybrid_cache import save_vectors

        originals = {"anchor":(1,0),"similar-to-anchor":(1,0),"similar-to-goal":(0,1),"shared":(1,1)}
        for key in originals:
            self.record(key,key)
        load_units(self.store,self.room,self.provider.version,[])
        save_vectors(self.store,self.room,self.provider.version,[
            ({"event_id":key,"text":key},vec) for key,vec in originals.items()])
        inputs=[]
        async def embed(texts):
            inputs.extend(texts)
            return [(0,1)]
        self.provider.embed=embed
        result=await self.search(anchor_event_id="anchor",anchor_goal="apply other part of method")
        self.assertEqual([r["id"] for r in result["semantic"]],["shared"])
        self.assertEqual(inputs,["apply other part of method"])
        with self.assertRaisesRegex(ValueError,"anchor"):
            await self.search(anchor_event_id="invisible",anchor_goal="outside")
        self.assertEqual(len(inputs),1)
        focused = await self.search(anchor_event_id="anchor", anchor_goal="apply other part of method",
                                    anchor_target="reduce interruptions")
        self.assertEqual(inputs[1:],["How can we practice the keyboard change? apply other part of method。reduce interruptions"])
        self.assertEqual([r["id"] for r in focused["semantic"]],["similar-to-goal"])
        scoped = await self.search(anchor_event_id="anchor", context="anch",
                                   anchor_goal="apply other part of method", anchor_target="reduce interruptions")
        self.assertNotIn("anchor", [r["id"] for r in scoped["review_candidates"]])
        with self.assertRaisesRegex(ValueError, "passage"):
            await self.search(anchor_event_id="anchor",context="unrelated",anchor_goal="action",anchor_target="outcome")
        with self.assertRaisesRegex(ValueError,"target"):
            await self.search(anchor_event_id="anchor", anchor_target="unbound")

    async def test_quoted_observation_and_complete_goal_share_one_batch_and_one_ranking(self):
        from memory_framework.hybrid_cache import save_vectors
        anchor = "先做标记。大家自行放回，我没再挨个提醒。"
        vectors = {"anchor":(1,0),"only-action":(1,0),"both":(1,1),"only-result":(0,1)}
        for key in vectors:
            self.record(key, anchor if key=="anchor" else key)
        load_units(self.store, self.room, self.provider.version, [])
        save_vectors(self.store, self.room, self.provider.version, [
            ({"event_id":key,"text":anchor if key=="anchor" else key},vec) for key,vec in vectors.items()])
        calls = []
        async def encode(inputs):
            calls.append(inputs)
            return [(10,0),(0,1)]
        self.provider.embed = encode
        result = await self.search(anchor_event_id="anchor",anchor_goal="贴标记",
                                   anchor_target="大家自行放回，我没再挨个提醒。")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("大家自行放回，我没再挨个提醒。"))
        self.assertEqual(calls[0][1],"大家自行放回")
        self.assertEqual(result["semantic"][0]["id"], "both")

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
