"""Retrieve scoped original events by words and by the method used in the event."""

import asyncio
from datetime import datetime, timezone
from itertools import zip_longest
import logging
import math

from .hybrid_cache import live_batch, load_units, save_vectors
from .hybrid_rank import (
    _unit, abstraction_messages, parse_abstraction, parse_weight, rank_units,
    weight_messages, weighted_fusion,
)


class HybridRecall:
    """Share one engine per provider/event loop."""

    def __init__(self, provider):
        if not isinstance(provider.version, str) or not provider.version.strip():
            raise ValueError("A version identifying the encoder and description policy is required")
        self.provider = provider
        self._jobs = {}
        self._index_slots = asyncio.Semaphore(2)

    async def _encode_batch(self, rows):
        descriptions = await asyncio.gather(*(self.provider.describe(row["text"]) for row in rows))
        summaries = [parse_abstraction(desc, row["text"])["summary"]
                     for row, desc in zip(rows, descriptions) if desc is not None]
        encoded = await self.provider.embed(summaries) if summaries else []
        if len(encoded) != len(summaries):
            raise ValueError("Expected one embedding per supported method")
        vectors = iter(encoded)
        return [(row, None if desc is None else next(vectors)) for row, desc in zip(rows, descriptions)]

    async def _index(self, store, scope, missing, fingerprints, visibility, write_batch):
        async with self._index_slots:
            # Keep provider batches unchanged. Amortize durable commits during a
            # full build; a time-budgeted build publishes every completed batch.
            for start in range(0, len(missing), write_batch):
                page = missing[start:start + write_batch]
                items = []
                try:
                    for offset in range(0, len(page), 4):
                        batch = await asyncio.to_thread(live_batch, store, scope, page[offset:offset + 4],
                                                        fingerprints, visibility)
                        if batch:
                            items.extend(await self._encode_batch(batch))
                finally:
                    if items:
                        await asyncio.to_thread(save_vectors, store, scope, self.provider.version, items)

    def _start_job(self, store, scope, missing, fingerprints, visibility, write_batch):
        key = (store.path.resolve(), scope.key)
        job = self._jobs.get(key)
        if job is None or job.done():
            job = asyncio.create_task(self._index(store, scope, missing, fingerprints, visibility, write_batch))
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
                     on_route=None, candidates_only=False):
        """Rank originals; result roles and evidence must still be checked before use.

        index_wait is an optional host latency budget in seconds for cold indexing.
        In that case coverage is explicit and the scoped background build may continue.
        candidates_only returns the two recall lanes and a bounded review pool.
        No weighting model sees the originals in this mode.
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
        visibility = dict(as_of=as_of, known_at=known_at, for_initiative=for_initiative)

        def snapshot():
            visible, lexical = store.hybrid_lexical_snapshot(
                scope, literal_query, limit=route_limit, kinds=kinds, since=since, exclude_event_id=exclude_event_id,
                anchor_event_id=anchor_event_id, **visibility)
            units = load_units(store, scope, self.provider.version, list(visible))
            return visible, lexical, units, [key for key in visible if key not in units]

        visible, lexical, cached, missing = await asyncio.to_thread(snapshot)
        if anchor_event_id is not None:
            if anchor_event_id not in visible:
                raise ValueError("Method anchor is not available in this scope and time")
            anchors = await asyncio.to_thread(live_batch, store, scope, [anchor_event_id], visible, visibility)
            if not anchors:
                raise ValueError("Method anchor is no longer available")
            context = anchors[0]["text"]
        deadline = None if index_wait is None else asyncio.get_running_loop().time() + index_wait
        while missing:
            job = self._start_job(store, scope, missing, visible, visibility, 32 if deadline is None else 4)
            timeout = None if deadline is None else max(0, deadline - asyncio.get_running_loop().time())
            completed, _ = await asyncio.wait([job], timeout=timeout)
            if completed:
                job.result()
            # Another concurrent turn may have built only an earlier snapshot.
            visible, lexical, cached, missing = await asyncio.to_thread(snapshot)
            if not completed or (deadline is not None and asyncio.get_running_loop().time() >= deadline):
                break

        semantic = []
        if any(v is not None and key != anchor_event_id for key, v in cached.items()):
            if anchor_event_id is not None:
                qvec = cached.get(anchor_event_id)
                semantic_query = context
            else:
                if semantic_query is None:
                    semantic_query = await self.provider.query(question, context, task, literal_query)
                if not isinstance(semantic_query, str):
                    raise ValueError("Expected a semantic query string")
                qvec = None
                if semantic_query.strip():
                    raw, = await self.provider.embed([semantic_query])
                    qvec = _unit(raw)
            if qvec is not None:
                semantic = await asyncio.to_thread(rank_units, qvec, cached, anchor_event_id, route_limit)

        async def refresh(*lanes):
            ids = list(dict.fromkeys(r["id"] for lane in lanes for r in lane))
            if anchor_event_id is not None:
                ids.append(anchor_event_id)

            def read_selected():
                current = {}
                for offset in range(0, len(ids), 20):
                    page = ids[offset:offset + 20]
                    rows = live_batch(store, scope, [key for key in page if key in visible], visible, visibility)
                    current.update((row["event_id"], row["text"]) for row in rows)
                return current

            current = await asyncio.to_thread(read_selected)
            if anchor_event_id is not None and current.get(anchor_event_id) != context:
                raise ValueError("Method anchor is no longer available")
            return tuple([dict(r, text=current[r["id"]]) for r in lane if r["id"] in current] for lane in lanes)

        lexical, semantic = await refresh(lexical, semantic)
        coverage = {"semantic_query": semantic_query, "eligible": len(visible), "indexed": len(cached),
                    "complete": not missing}
        if candidates_only:
            pool = {}
            for pair in zip_longest(lexical, semantic):
                for row in pair:
                    if row is not None:
                        pool.setdefault(row["id"], {"id": row["id"], "text": row["text"]})
            return {**coverage, "lexical": lexical, "semantic": semantic,
                    "review_candidates": list(pool.values())[:16]}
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
        return {**coverage, "ranked": fused[:limit], "review_candidates": list(union.values())[:16],
                "lexical": lexical, "semantic": semantic, "lexical_weight": weight}
