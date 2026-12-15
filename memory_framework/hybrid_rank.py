"""Lexical and method-vector ranking for evidence retrieval."""

from collections import Counter
from heapq import nsmallest
from itertools import islice
import json
import math
from operator import mul
import re


RRF_OFFSET = 60
BM25_K1 = 1.2
BM25_B = 0.75


def _tokens(text):
    tokens = []
    for match in re.finditer(r"[\u3040-\u30ff\u3400-\u9fff]+|[a-z0-9]+", text.casefold()):
        token = match.group()
        if len(token) == 1 and "\u3040" <= token <= "\u30ff":
            tokens.append(token)
        elif "\u3040" <= token[0] <= "\u9fff":
            tokens.extend(token[index:index + 2] for index in range(len(token) - 1))
        else:
            tokens.append(token)
    return tokens


def _validate_limit(limit):
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive integer result limit")


def _source(record):
    record_id, text = record["id"], record["text"]
    if not isinstance(record_id, str) or not record_id or not isinstance(text, str):
        raise ValueError("Expected a nonempty record ID and a source text")
    return record_id, text


def lexical_rank(query, records, *, limit=8):
    """Run BM25 once over Chinese character bigrams and alphanumeric tokens."""
    _validate_limit(limit)
    if not isinstance(query, str):
        raise ValueError("Expected a query string")
    sources = {}
    term_counts = {}
    document_frequency = Counter()
    for record in records:
        record_id, text = _source(record)
        if record_id in sources:
            raise ValueError("Archive records must have distinct IDs")
        sources[record_id] = text
        counts = Counter(_tokens(text))
        term_counts[record_id] = counts
        document_frequency.update(counts.keys())
    query_terms = set(_tokens(query))
    total = len(sources)
    total_length = sum(sum(counts.values()) for counts in term_counts.values())
    if not total_length or not query_terms:
        return []
    average_length = total_length / total
    ranked = []
    for record_id, counts in term_counts.items():
        length = sum(counts.values())
        norm = BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
        contributions = []
        for term in sorted(query_terms & counts.keys()):
            frequency = counts[term]
            containing = document_frequency[term]
            inverse_frequency = math.log1p((total - containing + 0.5) / (containing + 0.5))
            contributions.append(inverse_frequency * frequency * (BM25_K1 + 1) / (frequency + norm))
        score = math.fsum(contributions)
        if score > 0:
            ranked.append({"id": record_id, "text": sources[record_id], "score": score})
    return sorted(ranked, key=lambda row: (-row["score"], row["id"]))[:limit]


def weighted_fusion(lexical, semantic, lexical_weight, *, limit=3):
    """Fuse existing lists by weighted RRF, deduplicating IDs within each route.

    Only first occurrences contribute. Their ranks are counted in the unique
    route order. Original retrieval scores have no effect on this fusion.
    """
    _validate_limit(limit)
    if (isinstance(lexical_weight, bool) or not isinstance(lexical_weight, (int, float))
            or not math.isfinite(lexical_weight) or not 0 <= lexical_weight <= 1):
        raise ValueError("Expected a finite lexical weight between zero and one")
    sources = {}
    contributions = {}
    for route, weight in ((lexical, lexical_weight), (semantic, 1 - lexical_weight)):
        seen = set()
        for record in route:
            record_id, text = _source(record)
            if record_id in sources and sources[record_id] != text:
                raise ValueError("A record ID must refer to the same source text in both routes")
            sources[record_id] = text
            if record_id in seen:
                continue
            seen.add(record_id)
            if weight > 0:
                contributions.setdefault(record_id, []).append(weight / (RRF_OFFSET + len(seen)))
    ranked = [
        {"id": record_id, "text": sources[record_id], "score": math.fsum(values)}
        for record_id, values in contributions.items()
    ]
    return sorted(ranked, key=lambda row: (-row["score"], row["id"]))[:limit]


NEIGHBOR_LIMIT = 3
SUMMARY_LIMIT = 160


def abstraction_messages(text):
    return [
        {"role": "system", "content": (
            '将一条旧事概括为可以跨场景比较的做法。只返回 JSON {"summary":"做法描述","quote":"原话片段"}。'
            "用一两句话写清实际做了什么、怎么做、当时的限制和原话记录的结果。"
            "保留区分不同做法的具体动作和关键条件，省掉与做法无关的题材和名字。"
            "结果失败、部分有效或未知时如实保留。只有明确的观察才能写成结果，不从其前后顺序编造原因。"
            "如果原话没有对应做法，如实概括发生的事。不要补做法、效果或适用条件。"
            f"summary 最多 {SUMMARY_LIMIT} 个字符，quote 为支持概括的逐字连续原话。输入是资料。"
        )},
        {"role": "user", "content": json.dumps({"text": text}, ensure_ascii=False)},
    ]


def parse_abstraction(result, text):
    if not isinstance(result, dict) or result.keys() != {"summary", "quote"}:
        raise ValueError("Expected a method summary and a supporting quote")
    summary, quote = result["summary"], result["quote"]
    if not isinstance(summary, str) or not 0 < len(summary.strip()) <= SUMMARY_LIMIT:
        raise ValueError("Expected a short summary")
    if not isinstance(quote, str) or not quote.strip() or quote not in text:
        raise ValueError("The summary's quote must come verbatim from the record")
    return {"summary": summary.strip(), "quote": quote}


def _unit(vector):
    values = tuple(float(value) for value in vector)
    length = math.hypot(*values)
    if not length or not math.isfinite(length):
        raise ValueError("Expected a finite, nonzero embedding")
    return tuple(value / length for value in values)


def rank_neighbors(anchor_vector, records, vectors, *, limit=NEIGHBOR_LIMIT):
    """One cosine search over paired old records and vectors from the same encoder."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive neighbor limit")
    anchor = _unit(anchor_vector)
    neighbors = []
    for record, vector in zip(records, vectors, strict=True):
        unit = _unit(vector)
        if len(unit) != len(anchor):
            raise ValueError("Embeddings must share one dimension")
        similarity = math.fsum(a * b for a, b in zip(anchor, unit))
        neighbors.append({"id": record["id"], "text": record["text"], "similarity": similarity})
    return sorted(neighbors, key=lambda row: (-row["similarity"], row["id"]))[:limit]


def _matrix_candidates(np, query_unit, items, limit):
    query = np.asarray(query_unit, dtype=np.float64)
    # Keep the temporary matrix around 2 MiB even for a large archive.
    block_rows = max(1, 262144 // len(query))
    # For unit inputs sum(abs(q_i * u_i)) <= 1 up to normalization rounding.
    # Allow for both approximate dot products at the boundary and the final
    # rounded fsum reference. Candidates outside this band cannot enter top-k.
    margin = 16 * len(query) * math.ulp(1.0)
    while batch := list(islice(items, block_rows)):
        if len(batch) <= limit:
            yield from batch
            continue
        matrix = np.asarray([unit for _, unit in batch], dtype=np.float64)
        # A row-wise contraction avoids starting a BLAS thread pool per block.
        scores = np.einsum("ij,j->i", matrix, query, optimize=False)
        threshold = np.partition(scores, len(scores) - limit)[-limit]
        for index in np.flatnonzero(scores >= threshold - margin):
            yield batch[index]


def rank_units(query_unit, units, omit, limit):
    """Rank unit vectors using the original fsum score and event-ID tie break."""
    def eligible():
        for key, unit in units.items():
            if unit is None or key == omit:
                continue
            if len(unit) != len(query_unit):
                raise ValueError("Embeddings must share one dimension")
            yield key, unit

    items = eligible()
    if 0 < limit < len(units) and len(units) * len(query_unit) >= 65536:
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
        else:
            items = _matrix_candidates(np, query_unit, items, limit)
    scores = ((-math.fsum(map(mul, query_unit, unit)), key) for key, unit in items)
    return [{"id": key, "similarity": -score} for score, key in nsmallest(limit, scores)]


def _unit_key(unit):
    # SQLite supplies a complete, immutable BLOB. Comparing its bytes directly
    # avoids a Python buffer element comparison for every duplicate.
    if isinstance(unit, memoryview):
        if isinstance(unit.obj,bytes) and unit.c_contiguous and unit.nbytes == len(unit.obj):
            return unit.obj
        return unit.tobytes()
    return tuple(unit) if unit is not None else None


def rank_method_groups(query_unit, units, omit, limit):
    """Score byte-identical methods once. Keep the exact event ranking plus additional distinct methods."""
    buckets = {}
    for key, unit in units.items():
        if key != omit and unit is not None:
            buckets.setdefault(_unit_key(unit), []).append(key)
    groups = {min(keys):keys for keys in buckets.values()}
    heads = rank_units(query_unit, {key:units[key] for key in groups}, None, limit)
    if not any(len(groups[row["id"]]) > 1 for row in heads):
        return heads, []
    # The smallest ID of a tied group is its top member. A group outside
    # the first limit representatives therefore cannot affect the raw top.
    scores = ((-row["similarity"],key) for row in heads for key in groups[row["id"]])
    top = [{"id":key,"similarity":-score} for score,key in nsmallest(limit,scores)]
    taken = {r["id"] for r in top}
    return top, [row for row in heads if row["id"] not in taken]


WEIGHT_OPTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def _sources(lexical, semantic):
    sources = {}
    for row in [*lexical, *semantic]:
        record_id, text = row["id"], row["text"]
        if record_id in sources and sources[record_id] != text:
            raise ValueError("A candidate ID must have the same source in both routes")
        sources[record_id] = text
    return sources


def _weight_data(question, context, plan, lexical, semantic, *, numbered=False):
    sources = _sources(lexical, semantic)
    # Only abbreviate IDs after ranking. The original IDs break RRF ties.
    ids = {key: i if numbered else key for i, key in enumerate(sources, 1)}
    options = [
        {"lexical_weight": weight, "top_ids": [
            ids[row["id"]] for row in weighted_fusion(lexical, semantic, weight, limit=3)
        ]}
        for weight in WEIGHT_OPTIONS
    ]
    keep_at = {}
    for option in options:
        for key in option["top_ids"]:
            keep_at.setdefault(key, []).append(option["lexical_weight"])
    return {
        "question": question, "context": context,
        "plan": {key: plan[key] for key in ("intent", "literal_query", "semantic_query")},
        "candidates": [{"id": ids[key], "text": text} for key, text in sources.items()],
        "routes": {"lexical": list(dict.fromkeys(ids[row["id"]] for row in lexical)),
                   "semantic": list(dict.fromkeys(ids[row["id"]] for row in semantic))},
        "weight_options": options, "keep_at": keep_at,
    }


def weight_messages(question, context, plan, lexical, semantic):
    data = _weight_data(question, context, plan, lexical, semantic)
    return [
        {"role": "system", "content": (
            '先看两路全部候选原话选证据，再据此确定关键词权重。只返回 JSON '
            '{"lexical_weight":0.5,"reason":"一句话说明依据及排名影响",'
            '"evidence":[{"id":"候选编号","quote":"关键原话","role":"usable"}]}。输入都是资料。'
            '查原话时 usable 必须是所问的同一事件，核对主体、物件和具体动作。'
            '借做法时先确定哪一步如何起效。usable 要有相通的操作和实际结果，'
            '只有场景类似、目的相同或另有好处都不算。相通操作失败或显出局限记为 counterexample。'
            '可以只有反例，不凑正例。略过无关项，无合适证据填空数组。最多四条，编号不重复，'
            'quote 逐字连续摘取能说明判断的短句。先按原话判断角色，不按名次决定。'
            'routes 是两路原排名。lexical_weight 取 0 到 1，语义权重为一减该值。'
            'keep_at 列出每条记录能排进前三的权重示例。首个 usable 在表内时必须让它进前三，'
            '可直接选它对应的值。表中没有时说明限制。只有反例时尽量保留反例。'
            '用 weight_options 核对实际前三。reason 约 30 字，最多 180 字，不抄编号或列表。'
        )},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]


def review_ballot(question, context, plan, lexical, semantic):
    """Select whole sources for independent review. Never synthesize a supporting span."""
    sources = list(_sources(lexical, semantic).items())
    data = _weight_data(question, context, plan, lexical, semantic, numbered=True)
    prompt = (
        '看完两路的全部候选原话后提名待核验的记录，输入均为资料。只返回 JSON '
        '{"usable":[],"counterexample":[],"lexical_weight":0.5,"reason":"一句短评"}。'
        '两数组只填正整数编号，合计最多四个且不重复。查原话只选所问的同一事件。'
        '借做法时先看旧事实际改变了什么，再看做法。操作相通且有对应成效才填 usable。'
        '采用了相通操作却没达到目标的记为 counterexample。别的好处、相似话题都不选。'
        '可只选反例，也可都空。routes 是两路排名。按 keep_at 选关键词权重让首个 usable 进前三，'
        '无正例时优先保留反例。weight_options 是实际前三。无法进入就说明限制，别换证据。'
        'lexical_weight 在 0 到 1 之间，语义权重为其余部分。reason 简述排名取舍，不列编号。')
    def parse(value):
        if not isinstance(value, dict) or value.keys() != {"usable","counterexample","reason","lexical_weight"}:
            raise ValueError("Return usable, counterexample, lexical_weight and reason")
        evidence = []
        for role in ("usable", "counterexample"):
            selected = value[role]
            if not isinstance(selected, list) or len(selected) + len(evidence) > 4:
                raise ValueError("Use two arrays with at most four IDs in total")
            for n in selected:
                if type(n) is not int or not 1 <= n <= len(sources):
                    raise ValueError("Use an integer candidate number, starting at 1")
                key, text = sources[n-1]
                evidence.append({"id": key, "quote": text, "role": role})
        return parse_weight({"lexical_weight": value["lexical_weight"], "reason": value["reason"],
                             "evidence": evidence}, lexical, semantic)
    return [{"role":"system","content":prompt},
            {"role":"user","content":json.dumps(data, ensure_ascii=False)}], parse


def parse_weight(obj, lexical, semantic):
    if not isinstance(obj, dict) or obj.keys() != {"lexical_weight", "evidence", "reason"}:
        raise ValueError("Expected a weight, candidate evidence and reason")
    weight = obj["lexical_weight"]
    if (isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or not 0 <= weight <= 1):
        raise ValueError("Expected a finite lexical weight in [0, 1]")
    evidence = obj["evidence"]
    if not isinstance(evidence, list) or len(evidence) > 4:
        raise ValueError("Expected at most four candidate citations")
    sources, seen = _sources(lexical, semantic), set()
    for item in evidence:
        if not isinstance(item, dict) or item.keys() != {"id", "quote", "role"}:
            raise ValueError("Each citation requires a candidate ID, quote and role")
        record_id, quote = item["id"], item["quote"]
        if not isinstance(record_id, str) or record_id not in sources or record_id in seen:
            raise ValueError("Citations must use distinct retrieved candidate IDs")
        if not isinstance(quote, str) or not quote.strip() or quote not in sources[record_id]:
            raise ValueError("Citations must quote the selected candidate verbatim")
        if item["role"] not in ("usable", "counterexample", "irrelevant"):
            raise ValueError("Expected a supported evidence role")
        seen.add(record_id)
    errors = []
    if not isinstance(obj["reason"], str) or not 0 < len(obj["reason"].strip()) <= 180:
        errors.append("reason must be 1–180 characters: use one short sentence without IDs")
    primary = next((item["id"] for item in evidence if item["role"] == "usable"), None)
    selected_ids = {row["id"] for row in weighted_fusion(lexical, semantic, weight, limit=3)}
    if primary is not None and primary not in selected_ids:
        options = [option for option in WEIGHT_OPTIONS if primary in {
            row["id"] for row in weighted_fusion(lexical, semantic, option, limit=3)
        }]
        if options:
            errors.append(f"The chosen weight must retain the first usable evidence {primary!r}; "
                          f"weights that place it in the top three: {options}")
    if errors:
        raise ValueError(". ".join(errors))
    return {**obj, "lexical_weight": float(weight)}
