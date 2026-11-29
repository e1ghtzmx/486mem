"""Compare fixed and query-dependent fusion over the same two ranked lists."""

from collections import Counter
import math
import re


RRF_OFFSET = 60
BM25_K1 = 1.2
BM25_B = 0.75


def _tokens(text):
    tokens = []
    for match in re.finditer(r"[\u3400-\u9fff]+|[a-z0-9]+", text.casefold()):
        token = match.group()
        if "\u3400" <= token[0] <= "\u9fff":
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
