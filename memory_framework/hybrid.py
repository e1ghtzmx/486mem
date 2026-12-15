"""Retrieve scoped original events by words and by the method used in the event."""

import asyncio
from datetime import datetime, timezone
from itertools import zip_longest
import logging
import math
import re

from .hybrid_cache import live_batch, load_units, save_vectors
from .hybrid_rank import (
    _unit, _unit_key, abstraction_messages, parse_abstraction, parse_weight, rank_method_groups, rank_units,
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
                     on_route=None, candidates_only=False, anchor_goal=None, anchor_target=None):
        """Rank originals; result roles and evidence must still be checked before use.

        index_wait is an optional host latency budget in seconds for cold indexing.
        In that case coverage is explicit and the scoped background build may continue.
        candidates_only returns the two recall lanes and a bounded review pool.
        No weighting model sees the originals in this mode.
        An optional transfer goal refines the visible anchor's direction in one semantic search.
        """
        if task not in ("recall", "transfer") or not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a question and a recall or transfer task")
        if not isinstance(literal_query, str) or not isinstance(context, str):
            raise ValueError("Expected text for the literal query and context")
        if anchor_goal is not None and (task != "transfer" or semantic_query is not None or
                not isinstance(anchor_goal, str) or not 0 < len(anchor_goal.strip()) <= 150):
            raise ValueError("An anchor goal must be a bounded query for a transfer")
        if anchor_target is not None and (not anchor_goal or not isinstance(anchor_target, str)
                                          or not 0 < len(anchor_target.strip()) <= 75):
            raise ValueError("A transfer target requires a method query and a bounded outcome")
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

        # Keep a short reserve during the same two reads. Only a request for a
        # larger review pool can use it, and only to replace duplicates.
        depth = max(route_limit,min(16,limit)) if anchor_target and not candidates_only else route_limit

        def snapshot():
            visible, lexical = store.hybrid_lexical_snapshot(
                scope, literal_query, limit=depth, kinds=kinds, since=since, exclude_event_id=exclude_event_id,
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
            anchor_original = anchors[0]["text"]
            if anchor_target and context:
                if context not in anchor_original:
                    raise ValueError("Selected transfer passage is not in the visible anchor")
            else:
                context = anchor_original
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

        semantic, distinct = [], []
        if any(v is not None and key != anchor_event_id for key, v in cached.items()):
            if anchor_goal is not None:
                semantic_query = anchor_goal
                # A quoted outcome can carry the only cross-domain cue. Encode
                # its first observation separately, without discarding later
                # conditions from the full query or the independent review.
                if anchor_target:
                    cue = question.strip()[:240]
                    sep = "" if cue[-1] in "。！？" else " "
                    semantic_query = cue + sep + anchor_goal.rstrip("。") + "。" + anchor_target
                stored = cached.get(anchor_event_id)
                companion = stored if not anchor_target else None
                observation = ""
                if anchor_event_id and anchor_target and anchor_target in context:
                    observation = re.split(r"[，,。！？!?；;\n]", anchor_target, maxsplit=1)[0].strip()
                if observation:
                    raw, observed = await self.provider.embed([semantic_query, observation])
                    companion = _unit(observed)
                else:
                    raw, = await self.provider.embed([semantic_query])
                qvec = _unit(raw)
                if companion is not None:
                    combined = tuple(x+y for x,y in zip(qvec, companion, strict=True))
                    if any(combined):
                        qvec = _unit(combined)
            elif anchor_event_id is not None:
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
                if depth > route_limit:
                    semantic, distinct = await asyncio.to_thread(
                        rank_method_groups, qvec, cached, anchor_event_id, depth)
                else:
                    semantic = await asyncio.to_thread(rank_units, qvec, cached, anchor_event_id, depth)

        reserve = []
        if depth > route_limit:
            tails = zip_longest(lexical[route_limit:],semantic[route_limit:])
            lexical,semantic = lexical[:route_limit],semantic[:route_limit]
            seen = {r["id"] for r in lexical+semantic}
            capacity = min(depth,len(lexical)+len(semantic))
            for pair in tails:
                if len(seen)>=capacity:
                    break
                for row in pair:
                    if row and row["id"] not in seen and len(seen)<capacity:
                        reserve.append(row)
                        seen.add(row["id"])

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
            if anchor_event_id is not None and current.get(anchor_event_id) != anchor_original:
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
        suggestions = {}
        if lexical and semantic:
            if on_route is not None:
                on_route(list(dict.fromkeys(r["id"] for r in [*lexical, *semantic])))
            args = (question, context, task, literal_query, semantic_query, lexical, semantic)
            route = getattr(self.provider, "weight_with_evidence", None)
            if anchor_target and task == "transfer" and route is not None:
                decision = await route(*args)
                weight = decision["lexical_weight"]
                suggestions = {e["id"]: e for e in decision["evidence"]
                               if e["role"] in ("usable", "counterexample")}
            else:
                weight = await self.provider.weight(*args)
            lexical, semantic, reserve, distinct = await refresh(lexical, semantic, reserve, distinct)
        else:
            weight = 0.0 if semantic else 1.0
            reserve = []
            if distinct:
                semantic, distinct = await refresh(semantic,distinct)
        fused = weighted_fusion(lexical, semantic, weight, limit=2 * route_limit)
        # The strict evidence checker can inspect both lanes even when a zero
        # fusion weight omits one lane. The scored ranking itself is unchanged.
        union = {}
        for row in [*fused, *lexical, *semantic, *reserve]:
            union.setdefault(row["id"], {"id": row["id"], "text": row["text"]})
        # Route citations are hints for verification, never approved claims.
        # Keep the ranking intact and retain only hints still grounded after refresh.
        for key, hint in suggestions.items():
            if key in union and hint["quote"].strip() and hint["quote"] in union[key]["text"]:
                union[key]["review_role"] = hint["role"]
        review = list(union.values())[:16]
        if distinct:
            # Keep the first page and every live nomination. A method vector
            # is never proof that two records have the same text or outcome.
            # Allocate spare review slots to unseen methods before repeats.
            protected = {row["id"] for row in review[:route_limit]}
            protected.update(row["id"] for row in review if "review_role" in row)
            priority = [r for r in review if r["id"] in protected]
            seen = {_unit_key(cached.get(r["id"])) for r in priority}
            for row in [*review[route_limit:], *distinct]:
                if len(priority) >= depth:
                    break
                key = row["id"]
                unit = cached.get(key)
                signature = _unit_key(unit)
                if key not in protected and (unit is None or signature not in seen):
                    priority.append({"id":key, "text":row["text"]})
                    protected.add(key)
                    seen.add(signature)
            review = (priority + [r for r in review if r["id"] not in protected])[:16]
        return {**coverage, "ranked": fused[:limit], "review_candidates": review,
                "lexical": lexical, "semantic": semantic, "lexical_weight": weight}
