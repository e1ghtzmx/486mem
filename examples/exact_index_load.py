"""Measure on-disk acall_tool phases in separate Python invocations.

Use the same --framework-root, --db, --vectors and --out for a variant:
build creates an empty DB, ingests the archive and times its first lookup;
bulk repeats that cold build with up to 64 original events per transaction;
restart opens the completed DB and measures a process-cold lookup and warm turns;
live opens it again and times real query embeddings and the remote text model.
upgrade opens a separate copy of the baseline DB and times the first upgraded lookup.
vacuum measures optional VACUUM INTO a new file after the timed queries and upgrades.
Give the next variant a separate, nonexistent --db and a separate --out.

The source records, method descriptions and archived vectors come from the original
48-record benchmark. Expanded documents have unique registration metadata before
the unchanged original text. Supply --model-dir once to generate a missing
--vectors cache with the pinned CPU encoder, outside all reported timings.
Live timing also needs that encoder and a text client. The endpoint is returned
evidence rows, before chat reply generation.
"""
import argparse
import asyncio
from contextlib import closing
from collections import Counter
from datetime import date, timedelta
from functools import partial
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
from statistics import median
import sys
from time import perf_counter, process_time


SITES = ["关山", "南洲", "铜桥", "枫园", "镜湖", "石塘", "花街", "江岸"]
CONDITIONS = ["雨后清点", "轮班交接", "下班复核", "夜间值守", "试用回访", "周末抽检", "集中盘点"]
CUTOFF = "2025-12-31T23:59:59+00:00"


def milliseconds(start):
    return (perf_counter() - start) * 1000


def stats(samples):
    ordered = sorted(samples)
    return {"n": len(samples), "p50_ms": round(median(samples), 2),
            "p95_ms": round(ordered[math.ceil(len(ordered) * .95) - 1], 2)}


def disk_usage(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        page_size = db.execute("PRAGMA page_size").fetchone()[0]
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        free = db.execute("PRAGMA freelist_count").fetchone()[0]
    return {"file_bytes": path.stat().st_size, "page_size": page_size, "freelist_count": free,
            "occupied_bytes": (pages - free) * page_size, "reusable_bytes": free * page_size}


def measure_vacuum(args):
    if not args.upgrade_label or not args.vacuum_into or args.vacuum_into.exists():
        raise ValueError("Supply --upgrade-label and a new destination for --vacuum-into")
    report = json.loads(args.out.read_text(encoding="utf-8"))
    phase = report[args.upgrade_label]
    if disk_usage(args.db) != phase["disk"]:
        raise ValueError("The source file differs from the recorded upgrade")
    start = perf_counter()
    with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("VACUUM INTO ?", (str(args.vacuum_into.resolve()),))
    elapsed = milliseconds(start)
    phase["vacuum_into"] = {"elapsed_ms": round(elapsed, 2), "disk": disk_usage(args.vacuum_into)}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def archives(records, blocks):
    for group in range(blocks):
        for i, record in enumerate(records):
            n = group * len(records) + i
            day = date(2025, 1, 1) + timedelta(days=n % 350)
            site = SITES[(i + group * 3) % len(SITES)]
            condition = CONDITIONS[(i * 7 + group) % len(CONDITIONS)]
            source = f"{day} {site}第{group + 1}组登记（{condition}，流水号{n:05}）｜{record['text']}"
            yield f"a-{n:05}", day.isoformat() + "T08:00:00+00:00", source


class Replay:
    def __init__(self, reference, records, cases, vectors):
        self.version = "load-test/" + reference["embedding_model"] + "/" + reference["text_model"]
        self.methods = {r["text"]: reference["methods"][r["id"]] for r in records}
        self.queries = {c["question"]: reference["queries"][c["id"]]["semantic_query"] for c in cases}
        self.vectors = vectors
        self.calls = Counter()

    async def describe(self, text):
        self.calls["archived_descriptions"] += 1
        return self.methods[text.split("｜", 1)[1]]

    async def embed(self, texts):
        self.calls["replayed_vectors"] += len(texts)
        return [self.vectors[t] for t in texts]

    async def query(self, question, context, task, literal_query):
        self.calls["frozen_query"] += 1
        return self.queries[question]

    async def weight(self, *args):
        self.calls["fixed_weight"] += 1
        return 0.5


class InvalidModelResponse(ValueError):
    pass


class Live:
    """Pre-indexed documents, live text-model query/route and pinned CPU query encoding."""
    def __init__(self, version, client, model_dir, embedding_model):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        manifest = json.loads((model_dir / ".prepared.json").read_text(encoding="utf-8"))
        if f"{manifest['repo']}@{manifest['revision']} (int8 ONNX)" != embedding_model:
            raise ValueError("Encoder revision differs from the indexed documents")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model_dir / "onnx/model_quantized.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=1024)
        self.version, self.client, self.calls = version, client, Counter()
        self.timings = Counter()

    async def describe(self, _):
        raise ValueError("The live timing requires the cold build to finish first")

    async def embed(self, texts):
        import numpy as np
        start = perf_counter()
        if len(texts) != 1:
            raise ValueError("Expected one live query")
        ids = np.asarray([self.tokenizer.encode(texts[0]).ids], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if "token_type_ids" in self.inputs:
            feeds["token_type_ids"] = np.zeros_like(ids)
        hidden = (await asyncio.to_thread(self.session.run, None, feeds))[0][0, -1]
        values = [(hidden / np.linalg.norm(hidden)).tolist()]
        self.calls["live_embeddings"] += 1
        self.timings["query_encoding"] += milliseconds(start)
        return values

    async def ask(self, messages, parse, stage):
        for attempt in range(2):
            self.calls[stage] += 1
            start = perf_counter()
            answer = await self.client.ainvoke_raw(messages, response_format={"type": "json_object"})
            self.timings[stage] += milliseconds(start)
            if answer.model != "deepseek-flash":
                raise ValueError("Unexpected routing model")
            self.calls["input_tokens"] += answer.usage.prompt_tokens
            self.calls["output_tokens"] += answer.usage.completion_tokens
            content = answer.choices[0].message.content
            try:
                return parse(json.loads(content))
            except ValueError as exc:
                if attempt:
                    raise InvalidModelResponse(str(exc)) from exc
                messages = [*messages, {"role": "assistant", "content": content},
                            {"role": "user", "content": f"请按原格式修正并重新返回。校验错误：{exc}"}]

    async def query(self, question, context, task, literal_query):
        from memory_framework.method_query import abstraction_messages, parse_abstraction
        if task == "recall":
            return literal_query
        terms = [literal_query] if literal_query else []
        parse = partial(parse_abstraction, question=question, context=context, terms=terms)
        return (await self.ask(abstraction_messages(question, context, terms), parse, "live_query"))["query"]

    async def weight(self, question, context, task, literal_query, semantic_query, lexical, semantic):
        from memory_framework.hybrid import parse_weight, weight_messages
        plan = {"intent": task, "literal_query": literal_query, "semantic_query": semantic_query}
        messages = weight_messages(question, context, plan, lexical, semantic)
        try:
            return (await self.ask(messages, partial(parse_weight, lexical=lexical, semantic=semantic),
                                   "live_weight"))["lexical_weight"]
        except InvalidModelResponse:
            self.calls["fallback_after_invalid_weight"] += 1
            return 0.5


async def run(args):
    if args.phase == "vacuum":
        measure_vacuum(args)
        return
    sys.path.insert(0, str(args.framework_root.resolve()))
    from examples.formal_recall_benchmark import encode_inputs, fixture, load_json
    from memory_framework import MemoryBridge, MemoryStore, HybridRecall, Scope

    records, cases = fixture()
    reference = load_json(args.framework_root / "examples/formal_recall_reference.json")
    if args.vectors.is_file():
        vectors = load_json(args.vectors)
    else:
        if not args.model_dir:
            raise ValueError("A missing --vectors cache requires --model-dir for the pinned encoder")
        vectors = encode_inputs(args.model_dir, reference, records)
        args.vectors.parent.mkdir(parents=True, exist_ok=True)
        args.vectors.write_text(json.dumps(vectors), encoding="utf-8")
    is_build = args.phase in {"build", "bulk"}
    if is_build and args.db.exists():
        raise ValueError("Use a new database for a cold build")
    if args.phase == "upgrade":
        if not args.upgrade_from or not args.upgrade_from.is_file() or args.db.exists():
            raise ValueError("Supply --upgrade-from and a new --db path for its copy")
        source_uri = args.upgrade_from.resolve().as_uri() + "?mode=ro"
        with (closing(sqlite3.connect(source_uri, uri=True)) as src,
              closing(sqlite3.connect(args.db)) as dst):
            src.backup(dst)
    if not is_build and not args.db.is_file():
        raise ValueError("Run build in a separate process first")
    provider = Replay(reference, records, cases, vectors)
    report = (load_json(args.out) if args.out.exists() and args.phase != "build" else {})
    corpus = list(archives(records, args.blocks))
    corpus_hash = hashlib.sha256(json.dumps(corpus, ensure_ascii=False).encode()).hexdigest()
    dimension = len(next(iter(vectors.values())))
    if report and (report["corpus_sha256"], report["dimension"]) != (corpus_hash, dimension):
        raise ValueError("Mismatched corpus in prior measurement")
    report.update(rows=len(corpus), distinct_methods=len({r["summary"] for r in provider.methods.values()}),
                  text_model=reference["text_model"], embedding_model=reference["embedding_model"],
                  dimension=dimension, corpus_sha256=corpus_hash, python=platform.python_version(),
                  sqlite=sqlite3.sqlite_version, platform=platform.platform(), processor=platform.processor(),
                  logical_cpus=os.cpu_count(), percentiles="nearest-rank P95; median P50")
    scope = Scope("load", "486mem", "synthetic", "archive")
    start = perf_counter()
    store = MemoryStore(args.db)
    store_ms = milliseconds(start)
    bridge = MemoryBridge(store)
    phase = {"store_open_ms": round(store_ms, 2)}
    if args.phase == "build":
        start = perf_counter()
        for eid, when, text in corpus:
            store.record_event(scope, event_id=eid, kind="user_message", occurred_at=when, text=text)
        for i, case in enumerate(cases):
            store.record_event(scope, event_id="q-" + case["id"], kind="user_message",
                               occurred_at=f"2026-01-01T00:{i:02}:00+00:00", text=case["question"])
        phase["archive_ingest_ms"] = round(milliseconds(start), 2)
    if args.phase == "bulk":
        start = perf_counter()
        rows = [dict(event_id=eid, kind="user_message", occurred_at=when, text=text)
                for eid, when, text in corpus]
        rows.extend(dict(event_id="q-" + case["id"], kind="user_message",
                         occurred_at=f"2026-01-01T00:{i:02}:00+00:00", text=case["question"])
                    for i, case in enumerate(cases))
        for i in range(0, len(rows), 64):
            store.record_events(scope, rows[i:i + 64])
        phase["archive_ingest_ms"] = round(milliseconds(start), 2)
        phase["ingest_batch"] = 64

    client = None
    if args.phase == "live":
        spec = importlib.util.spec_from_file_location("load_client", args.client_module)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model, client = await module.make_client(args.host)
        if model != reference["text_model"]:
            raise ValueError("Live model differs from archive reference")
        provider = Live(provider.version, client, args.model_dir, reference["embedding_model"])
    engine = HybridRecall(provider)
    async def sample(case):
        cpu = process_time()
        start = perf_counter()
        output = await bridge.acall_tool(scope, "q-" + case["id"], "memory_recall", {
            "intent": "evidence", "as_of": CUTOFF, "query": reference["queries"][case["id"]]["literal_query"],
            "limit": 8}, retriever=engine, task=case["task"], context=case["context"])
        duration = milliseconds(start)
        if len(output) != 8:
            raise ValueError("Unexpected result count")
        return duration, [row["event_id"] for row in output], (process_time() - cpu) * 1000

    try:
        elapsed, _, cpu_ms = await sample(cases[0])
        phase["first_query_ms"] = round(elapsed, 2)
        phase["first_query_cpu_ms"] = round(cpu_ms, 2)
        phase["store_open_plus_first_query_ms"] = round(store_ms + elapsed, 2)
        phase["first_calls"] = dict(provider.calls)
        provider.calls.clear()
        if isinstance(provider, Live):
            provider.timings.clear()
        if args.phase == "paired_worker":
            print(json.dumps({"ready": True}), flush=True)
            for line in sys.stdin:
                elapsed, ids, cpu_ms = await sample(cases[int(line)])
                # A fixed amount of unrelated CPU work, outside retrieval timing.
                probe_start = perf_counter()
                sum(range(200_000))
                print(json.dumps([elapsed, ids, cpu_ms, milliseconds(probe_start)]), flush=True)
            return
        if args.phase == "bulk":
            # Verify an entire cycle outside the timed import and first lookup.
            orders = [(await sample(case))[1] for case in cases]
            phase["ordered_ids_one_cycle_sha256"] = hashlib.sha256(json.dumps(orders).encode()).hexdigest()
            phase["ordered_ids_repeated_four_cycles_sha256"] = hashlib.sha256(json.dumps(orders * 4).encode()).hexdigest()
        if args.phase in {"restart", "live"}:
            samples, cpu_samples, ids, measured = [], [], [], {}
            for i in range(args.samples):
                case = cases[i % len(cases)]
                elapsed, order, cpu_ms = await sample(case)
                samples.append(elapsed)
                cpu_samples.append(cpu_ms)
                ids.append(order)
                measured.setdefault(case["task"], []).append(elapsed)
            phase.update(warm=stats(samples), samples_ms=[round(v, 2) for v in samples], cpu=stats(cpu_samples),
                         by_task={k: stats(v) for k, v in measured.items()}, warm_calls=dict(provider.calls),
                         ordered_ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
            if isinstance(provider, Live):
                phase["cumulative_ms"] = {k: round(v, 2) for k, v in provider.timings.items()}
                phase["cumulative_ms"]["remaining_bridge_and_retrieval"] = round(
                    sum(samples) - sum(provider.timings.values()), 2)
    finally:
        await engine.aclose()
        if client:
            await client.aclose()
    phase["database_bytes"] = args.db.stat().st_size
    phase["disk"] = disk_usage(args.db)
    if args.phase == "upgrade":
        phase["source_disk"] = disk_usage(args.upgrade_from)
    label = args.upgrade_label if args.phase == "upgrade" and args.upgrade_label else args.phase
    report[label] = phase
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.phase, phase.get("warm", {}), phase["first_query_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("build", "bulk", "restart", "live", "upgrade", "vacuum", "paired_worker"), required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--upgrade-from", type=Path, help="Baseline DB to copy before measuring its upgrade")
    parser.add_argument("--upgrade-label", choices=("upgrade_baseline", "upgrade_indexed"),
                        help="Keep both older schema upgrades in a single report")
    parser.add_argument("--vacuum-into", type=Path, help="New file to measure post-upgrade compaction")
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--client-module", type=Path, help="Adapter exposing async make_client(host)")
    parser.add_argument("--host", type=Path, help="Isolated model configuration host")
    parser.add_argument("--model-dir", type=Path, help="Pinned int8 ONNX encoder profile")
    asyncio.run(run(parser.parse_args()))
