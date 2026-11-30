"""Replay the original cross-topic scenarios through the public 486mem retrieval API."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_framework import HybridRecall, MemoryStore, Scope
from memory_framework.hybrid import weighted_fusion

from .relation_vectors import parse_abstraction, rank_neighbors


HERE = Path(__file__).parent


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fixture():
    cases = load_json(HERE / "relation_cases.json")
    questions = {r["case_id"]: r for r in load_json(HERE / "hybrid_questions.json")}
    records, trials = [], []
    for case in cases:
        # Opaque IDs match the original experiments; the router never receives answer labels.
        ids = {r["id"]: "m-" + hashlib.blake2s((case["id"] + "\0" + r["id"]).encode(), digest_size=8).hexdigest()
               for r in case["archive"]}
        records.extend({"id": ids[row["id"]], "text": row["text"]} for row in case["archive"])
        expected = {key: [ids[r] for r in values] for key, values in case["expected"].items()}
        for task in ("recall", "transfer"):
            trials.append({"id": case["id"] + "/" + task, "task": task, "question": questions[case["id"]][task],
                           "context": case["anchor"]["text"], "expected": expected})
    if len(trials) != 12 or len({r["id"] for r in records}) != 48:
        raise ValueError("Expected the original 12 questions and 48 unique records")
    return sorted(records, key=lambda row: row["id"]), trials


def request_digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def measure(ids, expected):
    target = set(expected["transfer"])
    return {"ids": ids, "target_rank": next((r for r, i in enumerate(ids, 1) if i in target), None),
            "same_topic": [i for i in ids if i in expected["same_topic"]],
            "failed": [i for i in ids if i in expected["failed"]]}


def totals(trials):
    grouped = {}
    for task in ("recall", "transfer"):
        rows = [r for r in trials if r["task"] == task]
        by_arm = {}
        for mode in rows[0]["arms"]:
            results = [r["arms"][mode] for r in rows]
            by_arm[mode] = {
                "questions": len(rows),
                "target_at_3": sum(1 for r in results if r["target_rank"] and r["target_rank"] <= 3),
                "target_at_8": sum(r["target_rank"] is not None for r in results),
                "same_topic_at_3": sum(bool(set(r["same_topic"]) & set(r["ids"][:3])) for r in results),
                "failed_at_3": sum(bool(set(r["failed"]) & set(r["ids"][:3])) for r in results),
                "same_topic_at_8": sum(bool(r["same_topic"]) for r in results),
                "failed_at_8": sum(bool(r["failed"]) for r in results),
            }
        grouped[task] = by_arm
    return grouped


class BenchmarkProvider:
    def __init__(self, reference, records, vectors, route):
        self.version = reference["embedding_model"] + "/" + reference["text_model"]
        self.methods = {r["text"]: parse_abstraction(reference["methods"][r["id"]], r["text"])
                        for r in records}
        self.vectors = vectors
        self.weight = route

    async def describe(self, text):
        return self.methods[text]

    async def embed(self, texts):
        return [self.vectors[t] for t in texts]

    async def query(self, *args):
        raise AssertionError("All arms must use the same frozen queries")


async def run(reference, vectors, route):
    records, cases = fixture()
    engine = HybridRecall(BenchmarkProvider(reference, records, vectors, route))
    scope = Scope("benchmark", "486mem", "synthetic", "48-records")
    trials = []
    with TemporaryDirectory() as folder:
        store = MemoryStore(Path(folder) / "mem.sqlite")
        for row in records:
            store.record_event(scope, event_id=row["id"], kind="user_message", text=row["text"],
                               occurred_at="2025-01-01T00:00:00+00:00")
        for case in cases:
            query = reference["queries"][case["id"]]
            legacy = store.recall(scope, query["literal_query"], intent="evidence", limit=8)
            result = await engine.search(store, scope, case["question"], task=case["task"], context=case["context"],
                                         **query, limit=16, route_limit=8)
            lexical, semantic = result["lexical"], result["semantic"]
            fixed = weighted_fusion(lexical, semantic, 0.5, limit=8)
            raw = rank_neighbors(vectors[query["semantic_query"]], records, [vectors[r["text"]] for r in records],
                                 limit=8)
            rankings = {"old_store": [r["event_id"] for r in legacy], "lexical": [r["id"] for r in lexical],
                        "raw_vector": [r["id"] for r in raw], "semantic": [r["id"] for r in semantic],
                        "fixed": [r["id"] for r in fixed], "dynamic": [r["id"] for r in result["ranked"][:8]]}
            review_ids = [r["id"] for r in result["review_candidates"]]
            trials.append({"id": case["id"], "task": case["task"], "lexical_weight": result["lexical_weight"],
                           "review_pool": measure(review_ids, case["expected"]),
                           "arms": {arm: measure(ids, case["expected"]) for arm, ids in rankings.items()}})
    return {"records": len(records), "questions": len(trials), "summary": totals(trials), "trials": trials}


def encode_inputs(model_dir, reference, records):
    """Use the pinned historical ONNX CPU model with its original last-token pooling."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    manifest = load_json(model_dir / ".prepared.json")
    if f"{manifest['repo']}@{manifest['revision']} (int8 ONNX)" != reference["embedding_model"]:
        raise ValueError("Unexpected embedding model or revision")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model_dir / "onnx/model_quantized.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=1024)

    def encode(batch):
        tokens = tokenizer.encode_batch(batch)
        ids = np.zeros((len(tokens), max(len(t.ids) for t in tokens)), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, t in enumerate(tokens):
            ids[i, :len(t.ids)], mask[i, :len(t.attention_mask)] = t.ids, t.attention_mask
        feeds = {"input_ids": ids, "attention_mask": mask}
        if any(item.name == "token_type_ids" for item in session.get_inputs()):
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = session.run(None, feeds)[0]
        pooled = hidden[np.arange(len(batch)), mask.sum(axis=1) - 1]
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()

    # INT8 output can depend on batch composition. Preserve document order and
    # batch size. Query vectors are encoded individually, as for a single user turn.
    texts = [r["text"] for r in records] + [reference["methods"][r["id"]]["summary"] for r in records]
    vectors = {}
    for i in range(0, len(texts), 8):
        batch = texts[i:i + 8]
        vectors.update(zip(batch, encode(batch), strict=True))
    for query in reference["queries"].values():
        text = query["semantic_query"]
        if text not in vectors:
            vectors[text] = encode([text])[0]
    return vectors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Prepared local-text-retrieval-v1 profile")
    args = parser.parse_args()
    reference = load_json(HERE / "formal_recall_reference.json")
    records, _ = fixture()
    vectors = encode_inputs(args.model_dir, reference, records)
    from memory_framework.hybrid import parse_weight, weight_messages

    async def replay_weight(question, context, task, literal_query, semantic_query, lexical, semantic):
        plan = {"intent": task, "literal_query": literal_query, "semantic_query": semantic_query}
        messages = weight_messages(question, context, plan, lexical, semantic)
        saved = reference["routing"][request_digest(messages)]
        if saved.get("fallback"):
            return 0.5
        return parse_weight(saved["response"], lexical, semantic)["lexical_weight"]

    result = asyncio.run(run(reference, vectors, replay_weight))
    print(json.dumps(result, ensure_ascii=False, indent=2))
