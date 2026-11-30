"""Retrieve scoped original events by words and by the method used in the event."""

import asyncio
from datetime import datetime, timezone
import logging
import math

from .hybrid_cache import live_batch, load_vectors, save_vectors
from .hybrid_rank import (
    abstraction_messages, lexical_rank, parse_abstraction, parse_weight, rank_neighbors,
    weight_messages, weighted_fusion,
)


class HybridRecall:
    """Share one engine per provider/event loop. Only derived vectors are persisted."""

    def __init__(self, provider):
        if not isinstance(provider.version, str) or not provider.version.strip():
            raise ValueError("A version identifying the encoder and description policy is required")
        self.provider = provider
        self._jobs = {}
        self._index_slots = asyncio.Semaphore(2)

    async def _index(self, store, scope, missing):
        async with self._index_slots:
            for start in range(0, len(missing), 4):
                batch = await asyncio.to_thread(live_batch, store, scope, missing[start:start + 4])
                if not batch:
                    continue
                descriptions = await asyncio.gather(*(self.provider.describe(r["text"]) for r in batch))
                summaries = [parse_abstraction(d, r["text"])["summary"]
                             for r, d in zip(batch, descriptions) if d is not None]
                encoded = await self.provider.embed(summaries) if summaries else []
                if len(encoded) != len(summaries):
                    raise ValueError("Expected one embedding per supported method")
                vectors = iter(encoded)
                items = [(row, None if desc is None else next(vectors)) for row, desc in zip(batch, descriptions)]
                await asyncio.to_thread(save_vectors, store, scope, self.provider.version, items)

    def _start_job(self, store, scope, missing):
        key = (store.path.resolve(), scope.key)
        job = self._jobs.get(key)
        if job is None or job.done():
            job = asyncio.create_task(self._index(store, scope, missing))
            self._jobs[key] = job

            def finished(task):
                if self._jobs.get(key) is task:
                    self._jobs.pop(key)
                if not task.cancelled() and (error := task.exception()) is not None:
                    logging.getLogger(__name__).warning("Method indexing failed (%s)", type(error).__name__)

            job.add_done_callback(finished)
        return job

    async def aclose(self):
        jobs = list(self._jobs.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    async def search(self, store, scope, question, *, task, literal_query, context="", semantic_query=None,
                     limit=8, route_limit=8, as_of=None, known_at=None, exclude_event_id=None,
                     kinds=None, since=None, for_initiative=False, index_wait=None, anchor_event_id=None,
                     on_route=None):
        """Rank originals; result roles and evidence must still be checked before use.

        index_wait is an optional host latency budget in seconds for cold indexing.
        In that case coverage is explicit and the scoped background build may continue.
        """
        if task not in ("recall", "transfer") or not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a question and a recall or transfer task")
        if not isinstance(literal_query, str) or not isinstance(context, str):
            raise ValueError("Expected text for the literal query and context")
        if any(type(n) is not int or not 1 <= n <= 20 for n in (limit, route_limit)):
            raise ValueError("Expected route and result limits from 1 to 20")
        if index_wait is not None and (type(index_wait) not in (int, float)
                                       or not math.isfinite(index_wait) or index_wait < 0):
            raise ValueError("Expected a nonnegative finite indexing budget")
        now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        as_of = now if as_of is None else as_of
        known_at = now if known_at is None else known_at
        if kinds is None:
            kinds = ("user_message",) if task == "transfer" else ("user_message", "assistant_message")
        def visible():
            return list(store.iter_recall_sources(scope, as_of=as_of, known_at=known_at, since=since, kinds=kinds,
                                                  for_initiative=for_initiative, exclude_event_id=exclude_event_id))

        rows = await asyncio.to_thread(visible)
        anchor = None
        if anchor_event_id is not None:
            anchor = next((row for row in rows if row["event_id"] == anchor_event_id), None)
            if anchor is None:
                raise ValueError("Method anchor is not available in this scope and time")
            context = anchor["text"]
        keys = [r["event_id"] for r in rows]
        cached = await asyncio.to_thread(load_vectors, store, scope, self.provider.version, keys)
        missing = [r for r in rows if r["event_id"] not in cached]
        deadline = None if index_wait is None else asyncio.get_running_loop().time() + index_wait
        while missing:
            job = self._start_job(store, scope, missing)
            timeout = None if deadline is None else max(0, deadline - asyncio.get_running_loop().time())
            completed, _ = await asyncio.wait([job], timeout=timeout)
            if completed:
                job.result()
            # Another concurrent turn may have built only an earlier snapshot.
            rows = await asyncio.to_thread(visible)
            keys = [r["event_id"] for r in rows]
            cached = await asyncio.to_thread(load_vectors, store, scope, self.provider.version, keys)
            missing = [r for r in rows if r["event_id"] not in cached]
            if not completed or (deadline is not None and asyncio.get_running_loop().time() >= deadline):
                break

        records = [{"id": r["event_id"], "text": r["text"]} for r in rows if r["event_id"] != anchor_event_id]
        lexical = await asyncio.to_thread(lexical_rank, literal_query, records, limit=route_limit)
        sources = [r for r in records if cached.get(r["id"]) is not None]
        semantic = []
        if sources:
            if anchor is not None:
                qvec = cached.get(anchor_event_id)
                semantic_query = context
            else:
                if semantic_query is None:
                    semantic_query = await self.provider.query(question, context, task, literal_query)
                if not isinstance(semantic_query, str):
                    raise ValueError("Expected a semantic query string")
                qvec = None
                if semantic_query.strip():
                    qvec, = await self.provider.embed([semantic_query])
            if qvec is not None:
                semantic = await asyncio.to_thread(rank_neighbors, qvec, sources, [cached[r["id"]] for r in sources],
                                                   limit=route_limit)

        async def refresh(*lanes):
            ids = list(dict.fromkeys(r["id"] for lane in lanes for r in lane))
            if anchor is not None:
                ids.append(anchor_event_id)

            def read_selected():
                current = {}
                for offset in range(0, len(ids), 20):
                    rows = store.read_evidence(scope, ids[offset:offset + 20], as_of=as_of, known_at=known_at,
                                               for_initiative=for_initiative)
                    current.update((row["event_id"], row["text"]) for row in rows)
                return current

            current = await asyncio.to_thread(read_selected)
            if anchor is not None and current.get(anchor_event_id) != context:
                raise ValueError("Method anchor is no longer available")
            return tuple([r for r in lane if current.get(r["id"]) == r["text"]] for lane in lanes)

        lexical, semantic = await refresh(lexical, semantic)
        if lexical and semantic:
            if on_route is not None:
                on_route(list(dict.fromkeys(r["id"] for r in [*lexical, *semantic])))
            weight = await self.provider.weight(question, context, task, literal_query, semantic_query, lexical, semantic)
            lexical, semantic = await refresh(lexical, semantic)
        else:
            weight = 0.0 if semantic else 1.0
        fused = weighted_fusion(lexical, semantic, weight, limit=2 * route_limit)
        # The strict evidence checker can inspect both lanes even when a zero
        # fusion weight omits one lane. The scored ranking itself is unchanged.
        union = {}
        for row in [*fused, *lexical, *semantic]:
            union.setdefault(row["id"], {"id": row["id"], "text": row["text"]})
        return {"ranked": fused[:limit], "review_candidates": list(union.values())[:16],
                "lexical": lexical, "semantic": semantic, "lexical_weight": weight,
                "semantic_query": semantic_query, "eligible": len(rows), "indexed": len(cached),
                "complete": not missing}
