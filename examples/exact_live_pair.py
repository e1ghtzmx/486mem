"""Time live evidence recall in two resident workers, reversing each pair on its second visit.

Supply --variant twice as NAME REV ROOT DB for independently verified checkouts
and their populated benchmark databases (indexed first, compact second).
The revision labels document the external check. Workers validate corpus sizes,
the common fixture digest, the configured model and the local encoder revision.
Each observation includes the public bridge call through its returned evidence.
"""

import argparse
import asyncio
from contextlib import closing
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import perf_counter, process_time

from exact_index_load import CUTOFF, InvalidModelResponse, Live, milliseconds


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


class TimedClient:
    def __init__(self, client):
        self.inner = client
        self.stage = None
        self.attempts = []

    async def ainvoke_raw(self, messages, **kwargs):
        row = {"stage": self.stage, "valid": False, "messages": messages}
        self.attempts.append(row)
        start = perf_counter()
        try:
            response = await self.inner.ainvoke_raw(messages, **kwargs)
        finally:
            row["elapsed_ms"] = milliseconds(start)
        row.update(input_tokens=response.usage.prompt_tokens, output_tokens=response.usage.completion_tokens,
                   model=response.model)
        return response


class TracedLive(Live):
    def reset(self):
        self.calls.clear()
        self.timings.clear()
        self.client.attempts.clear()
        self.lane_inputs = None
        self.route_weight = None
        self.stage_wall = {"rewrite": 0.0, "weight": 0.0}

    async def ask(self, messages, parse, stage):
        self.client.stage = stage
        def checked(value):
            result = parse(value)
            self.client.attempts[-1]["valid"] = True
            return result
        return await super().ask(messages, checked, stage)

    async def query(self, *args):
        start = perf_counter()
        try:
            return await super().query(*args)
        finally:
            self.stage_wall["rewrite"] += milliseconds(start)

    async def weight(self, question, context, task, literal_query, semantic_query, lexical, semantic):
        self.lane_inputs = (literal_query, semantic_query, lexical, semantic)
        start = perf_counter()
        try:
            self.route_weight = await super().weight(question, context, task, literal_query, semantic_query,
                                                      lexical, semantic)
            return self.route_weight
        finally:
            self.stage_wall["weight"] += milliseconds(start)

    def trace(self, elapsed):
        attempts = self.client.attempts
        rewrite = sum(a["elapsed_ms"] for a in attempts if a["stage"] == "live_query")
        weight = sum(a["elapsed_ms"] for a in attempts if a["stage"] == "live_weight")
        encoding = self.timings["query_encoding"]
        local = elapsed - rewrite - weight - encoding
        stage_local = sum(self.stage_wall.values()) - rewrite - weight
        components = dict(rewrite_request=rewrite, query_encoding=encoding, weight_request=weight,
                          local_remainder=local)
        result = {"total_ms": round(elapsed, 3), "components_ms": {k: round(v, 3) for k, v in components.items()},
                  "local_detail_ms": {"provider_prompt_validation_overhead": round(stage_local, 3),
                                      "bridge_and_retrieval": round(local - stage_local, 3)},
                  "attempts": [], "fallback": "fixed_0.5" if self.calls["fallback_after_invalid_weight"] else None,
                  "lexical_weight": self.route_weight}
        for a in attempts:
            row = {k: v for k, v in a.items() if k != "messages"}
            row["elapsed_ms"] = round(row["elapsed_ms"], 3)
            row["messages_sha256"] = digest(a["messages"])
            result["attempts"].append(row)
        if self.lane_inputs:
            literal, semantic_query, lexical, semantic = self.lane_inputs
            result.update(literal_sha256=digest(literal), semantic_query_sha256=digest(semantic_query))
            for key, lane in (("lexical", lexical), ("semantic", semantic)):
                result[key + "_ids_sha256"] = digest([r["id"] for r in lane])
                result[key + "_candidates_sha256"] = digest(lane)
                result[key + "_count"] = len(lane)
        return result


async def worker(args):
    name, revision, root, db_path = next(v for v in args.variant if v[0] == args.worker)
    root, db_path = Path(root).resolve(), Path(db_path).resolve()
    if not db_path.is_file():
        raise ValueError("Missing benchmark DB")
    sys.path.insert(0, str(root))
    from examples.formal_recall_benchmark import fixture, load_json
    from memory_framework import MemoryBridge, MemoryStore, HybridRecall, Scope
    scope = Scope("load", "486mem", "synthetic", "archive")
    reference = load_json(root / "examples/formal_recall_reference.json")
    records, cases = fixture()
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        archives, = db.execute("SELECT count(*) FROM events WHERE scope=? AND occurred_at<=? AND redacted=0",
                               (scope.key, CUTOFF)).fetchone()
        count, = db.execute("SELECT count(*) FROM events").fetchone()
    if (archives, count, len(records), len(cases)) != (3072, 3084, 48, 12):
        raise ValueError("Unexpected archive or question set")
    client_spec = importlib.util.spec_from_file_location("pair_client", args.client_module)
    module = importlib.util.module_from_spec(client_spec)
    client_spec.loader.exec_module(module)
    model, client = await module.make_client(args.host)
    if model != reference["text_model"]:
        raise ValueError("Different live text model")
    version = "load-test/" + reference["embedding_model"] + "/" + model
    provider = TracedLive(version, TimedClient(client), args.model_dir, reference["embedding_model"])
    engine = HybridRecall(provider)
    bridge = MemoryBridge(MemoryStore(db_path))

    async def sample(case):
        provider.reset()
        literal = reference["queries"][case["id"]]["literal_query"]
        cpu = process_time()
        start = perf_counter()
        error = None
        try:
            rows = await bridge.acall_tool(scope, "q-" + case["id"], "memory_recall",
                        {"intent": "evidence", "as_of": CUTOFF, "query": literal, "limit": 8},
                        retriever=engine, task=case["task"], context=case["context"])
        except InvalidModelResponse:
            error = "InvalidModelResponse"
        elapsed = milliseconds(start)
        cpu_ms = (process_time() - cpu) * 1000
        result = provider.trace(elapsed)
        result.update(variant=name, case_id=case["id"], task=case["task"], cpu_ms=round(cpu_ms, 3), error=error)
        if not error:
            if len(rows) != 8 or not provider.lane_inputs or provider.calls["live_embeddings"] != 1:
                raise ValueError("Incomplete evidence or route measurement")
            result["returned_ids_sha256"] = digest([r["event_id"] for r in rows])
        return result

    try:
        print(json.dumps({"variant": name, "revision": revision, "archive_rows": archives, "stored_events": count,
                          "fixture_digest": digest([records, cases]), "text_model": model,
                          "embedding_model": reference["embedding_model"]}), flush=True)
        for line in sys.stdin:
            print(json.dumps(await sample(cases[int(line)])), flush=True)
    finally:
        await engine.aclose()
        await client.aclose()


def run(args):
    if args.out.exists():
        raise ValueError("Use a new result path")
    names = [v[0] for v in args.variant]
    if set(names) != {"indexed", "compact"} or len(names) != 2:
        raise ValueError("Supply distinct indexed and compact variants")
    report = {"metadata": {}, "warmups": [], "failed_requests": [], "samples": [], "complete": False,
              "schedule": "Alternating by question within each round, reverse same question on round two; single flight.",
              "timing": "Client await for rewrite/weight (incl. HTTP, service and deserialization); local Jina encoding; residual includes local prompt checks. Hashing, IPC, warmups and final chat generation excluded."}
    workers = {}
    def save():
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.out)

    def send(name, i, tags):
        for number in range(1, 3):
            proc = workers[name]
            print(i, file=proc.stdin, flush=True)
            row = json.loads(proc.stdout.readline())
            row.update(tags, request_attempt=number)
            if not row["error"]:
                return row
            report["failed_requests"].append(row)
            save()
        raise ValueError("Two invalid responses in the same slot; partial observations preserved")

    try:
        for name in names:
            command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                       *sys.argv[1:], "--worker", name]
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            workers[name] = proc
            report["metadata"][name] = json.loads(proc.stdout.readline())
        if len({r["fixture_digest"] for r in report["metadata"].values()}) != 1:
            raise ValueError("Fixture differs")
        for name in names:
            report["warmups"].append(send(name, 0, {"round": 0, "position": names.index(name) + 1}))
        save()
        for cycle in range(2):
            for i in range(12):
                order = names if (cycle + i) % 2 == 0 else names[::-1]
                for position, name in enumerate(order, 1):
                    report["samples"].append(send(name, i, {"round": cycle + 1, "position": position}))
                    save()
                print(f"Completed paired question {cycle * 12 + i + 1}/24", flush=True)
    finally:
        for proc in workers.values():
            proc.stdin.close()
        for proc in workers.values():
            proc.wait()
            proc.stdout.close()
    if any(proc.returncode for proc in workers.values()):
        raise RuntimeError("Paired worker failed")
    report["complete"] = True
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", nargs=4, action="append", required=True, metavar=("NAME", "REV", "ROOT", "DB"))
    parser.add_argument("--client-module", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=("indexed", "compact"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        asyncio.run(worker(args))
    else:
        run(args)
