"""Compare retention policies over a frozen set of sparse method vectors."""

import math


def select_arms(vectors, *, fixed_k=2):
    """Keep full, fixed-width, and adaptive versions of the same input weights.

    Fixed keeps up to K entries per vector. Adaptive reserves one entry per
    nonempty vector and caps each vector at 2K. The remaining budget goes to
    entries ranked by weight divided by that vector's maximum weight. Equal
    ratios favor shallower entries, then higher original weights and IDs.
    """
    if type(fixed_k) is not int or fixed_k < 1:
        raise ValueError("Expected a positive fixed K")

    full = {record_id: dict(vector) for record_id, vector in vectors.items()}
    fixed = {}
    adaptive = {}
    remaining = []
    extras = 0
    for record_id, vector in full.items():
        if any(not math.isfinite(weight) or weight <= 0 for weight in vector.values()):
            raise ValueError("Expected finite, positive feature weights")
        ordered = sorted(vector.items(), key=lambda entry: (-entry[1], entry[0]))
        fixed[record_id] = dict(ordered[:fixed_k])
        adaptive[record_id] = dict(ordered[:1])
        if not ordered:
            continue
        extras += len(fixed[record_id]) - 1
        maximum = ordered[0][1]
        for position, (feature_id, weight) in enumerate(ordered[1:2 * fixed_k], start=1):
            remaining.append((-weight / maximum, position, -weight, record_id, feature_id))

    remaining.sort()
    for _, _, _, record_id, feature_id in remaining[:extras]:
        adaptive[record_id][feature_id] = full[record_id][feature_id]
    return {"full": full, "fixed": fixed, "adaptive": adaptive}


def _unit(vector):
    maximum = max(vector.values(), default=0)
    if not maximum:
        return {}
    scaled = {feature: weight / maximum for feature, weight in vector.items()}
    length = math.hypot(*scaled.values())
    return {feature: weight / length for feature, weight in scaled.items()}


def sparse_rank(anchor_vector, records, vectors, *, limit=3):
    """Return up to three records with positive cosine over shared dimensions."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive neighbor limit")
    anchor = _unit(anchor_vector)
    if not anchor:
        return []
    neighbors = []
    for record in records:
        unit = _unit(vectors[record["id"]])
        similarity = math.fsum(weight * unit.get(feature, 0) for feature, weight in anchor.items())
        if similarity > 0:
            neighbors.append({"id": record["id"], "text": record["text"], "similarity": similarity})
    return sorted(neighbors, key=lambda row: (-row["similarity"], row["id"]))[:limit]
