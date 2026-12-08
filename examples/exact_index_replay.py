"""Compare two checkouts on the frozen 48-record archive without contacting a model or bot."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


# Exact occurrences in (original evidence, previously delivered reply). The
# paraphrase need not be verbatim; each pair records the observed result.
OUTCOMES = {
    "visible-location": (("也能收对", "也能收对"), ("还是放反了", "还是放反了")),
    "anonymous-questions": (("也填了怎么区分两种标签", "也填了怎么区分两种标签"),
                            ("只收到两张空白纸", "只收到两张空白纸")),
    "rehearse-the-join": (("交过去都没掉", "连续几轮都没掉"), ("挤在一起", "又挤在一起")),
    "individual-readback": (("没有把订书收走", "书没被收走"), ("另一户漏了", "漏了一户")),
    "representative-small-trial": (("换了处理方法才继续铺", "换方法后才铺剩下的"),
                                   ("有一批标签滑掉了", "结露后一批滑掉")),
    "batch-interruptions-at-boundaries": (("少了很多从头数一排", "少了从头重来"),
                                           ("观众已经看了几分钟空白", "空白几分钟")),
}


async def capture(checkout, vectors_path):
    # Each checkout is loaded in its own interpreter and gets its own new SQLite DB.
    sys.path.insert(0, str(checkout.resolve()))
    from examples.formal_recall_benchmark import fixture, run, request_digest
    from memory_framework.hybrid_rank import parse_weight, weight_messages

    folder = checkout / "examples"
    reference = load(folder / "formal_recall_reference.json")
    records, trials = fixture()
    lane_scores = {}

    async def route(question, context, task, literal_query, semantic_query, lexical, semantic):
        plan = {"intent": task, "literal_query": literal_query, "semantic_query": semantic_query}
        key = request_digest(weight_messages(question, context, plan, lexical, semantic))
        saved = reference["routing"][key]  # only return a model response for exactly its original input
        case_id = next(row["id"] for row in trials if row["question"] == question and row["task"] == task)
        lane_scores[case_id] = {
            "route_request": key,
            "lexical": [[r["id"], r["score"]] for r in lexical],
            "semantic": [[r["id"], r["similarity"]] for r in semantic],
        }
        return 0.5 if saved.get("fallback") else parse_weight(saved["response"], lexical, semantic)["lexical_weight"]

    result = await run(reference, load(vectors_path), route)
    if len(lane_scores) != 12:
        raise ValueError("Did not exercise both routes on every question")
    return {"trials_digest": digest(result["trials"]), "scores": lane_scores,
            "pools": {r["id"]: r["review_pool"]["ids"] for r in result["trials"]}}


def snapshot(checkout, vectors):
    command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
               "--capture", str(checkout), "--vectors", str(vectors)]
    output = subprocess.check_output(command, encoding="utf-8")
    return json.loads(output)


def compare(baseline, candidate, vectors):
    sys.path.insert(0, str(candidate.resolve()))
    from examples.formal_recall_benchmark import fixture

    records, cases = fixture()
    originals = {row["id"]: row["text"] for row in records}
    frozen = load(candidate / "examples" / "formal_recall_reference.json")
    approved = load(candidate / "examples" / "experience_reference_benchmark.json")
    answers = {row["case"]: row for row in approved["trials"]}
    before, after = snapshot(baseline, vectors), snapshot(candidate, vectors)
    for case in cases:
        key = case["id"]
        for lane in ("lexical", "semantic", "route_request"):
            if before["scores"][key][lane] != after["scores"][key][lane]:
                raise ValueError(f"{key}: {lane} differs between the reference and candidate")
        if before["pools"][key] != after["pools"][key]:
            raise ValueError(f"{key}: evidence review candidate order changed")
    if before["trials_digest"] != after["trials_digest"] or after["trials_digest"] != approved["ranked_trials_sha256"]:
        raise ValueError("The original model judgments apply to a different ranking")

    report = {"records": len(records), "questions": len(cases), "embedding_model": frozen["embedding_model"],
              "routing_model": frozen["text_model"], "archive_and_questions_sha256": digest([records, cases]),
              "ranked_trials_sha256": after["trials_digest"], "vector_inputs_sha256": digest(load(vectors)),
              "evidence_check": "Previously delivered replies and approvals replayed against the unchanged candidate pools.",
              "trials": []}
    counts = {"originals": 0, "successes": 0, "counterexamples": 0}
    for case in cases:
        key = case["id"]
        answer = answers[key]
        pool = after["pools"][key]
        expected = {record_id: "usable" for record_id in case["expected"]["transfer"]}
        if case["task"] == "transfer":
            expected.update({record_id: "counterexample" for record_id in case["expected"]["failed"]})
        if (dict(answer["approved"]) != expected or len(answer["approved"]) != len(expected)
                or set(answer["used_archive_ids"]) != set(expected)
                or not set(expected).issubset(pool)):
            raise ValueError(f"{key}: selected candidates do not support the previously used evidence")
        checks = []
        for record_id, role in expected.items():
            check = {"id": record_id, "role": role, "review_rank": pool.index(record_id) + 1}
            if case["task"] == "transfer":
                success, failure = OUTCOMES[key.split("/")[0]]
                original_phrase, reply_phrase = failure if role == "counterexample" else success
                if original_phrase not in originals[record_id] or reply_phrase not in answer["actual_reply"]:
                    raise ValueError(f"{key}: {role} outcome missing from its source or from the frozen final reply")
                check.update(source_outcome=original_phrase, reply_outcome=reply_phrase)
                counts["counterexamples" if role == "counterexample" else "successes"] += 1
            else:
                counts["originals"] += 1
            checks.append(check)
        report["trials"].append({"case": key, **after["scores"][key], "before_after_identical": True,
                                 "review_pool": pool, "used": checks, "frozen_reply": answer["actual_reply"]})
    report["retained"] = counts
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, help="Unmodified 486mem checkout at e3c7395")
    parser.add_argument("--candidate", type=Path, default=ROOT)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--vectors", type=Path, help="Historical JSON mapping source/method/query text to vector")
    inputs.add_argument("--model-dir", type=Path, help="Re-encode both arms once using the pinned historical ONNX model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--capture", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.capture:
        print(json.dumps(asyncio.run(capture(args.capture, args.vectors)), ensure_ascii=False))
        return
    if not args.baseline:
        parser.error("--baseline is required")
    with TemporaryDirectory() as tmp:
        vectors = args.vectors
        if args.model_dir:
            sys.path.insert(0, str(args.candidate.resolve()))
            from examples.formal_recall_benchmark import fixture, encode_inputs
            reference = load(args.candidate / "examples" / "formal_recall_reference.json")
            vectors = Path(tmp) / "vectors.json"
            vectors.write_text(json.dumps(encode_inputs(args.model_dir, reference, fixture()[0]),
                                          ensure_ascii=False), encoding="utf-8")
        result = compare(args.baseline, args.candidate, vectors)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(json.dumps(result["retained"]) if args.out else output)


if __name__ == "__main__":
    main()
