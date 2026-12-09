"""Interleaved, network-free experiment on the local 486mem recall bridge.

Example (run exact_index_replay.py separately on the 48-record fixture):
  matrix_route_eval.py --baseline BASE --candidate NEW --db FULLY_INDEXED_DB
     --vectors FROZEN_EMBEDDINGS_JSON --out MEASUREMENTS_JSON
"""
import argparse
import asyncio
from contextlib import closing
import ctypes
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


PUBLIC = Path(__file__).resolve()
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"


def pin():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
        current = ctypes.c_void_p(-1)
        if not kernel.GetProcessAffinityMask(current, ctypes.byref(mask), ctypes.byref(system_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        chosen = select_cpu(mask.value)
        if not kernel.SetProcessAffinityMask(current, ctypes.c_size_t(1 << chosen)):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        available = os.sched_getaffinity(0)
        chosen = 4 if 4 in available else min(available)
        os.sched_setaffinity(0, {chosen})
    return chosen


def select_cpu(mask):
    if mask & (1 << 4):
        return 4
    return (mask & -mask).bit_length() - 1


def send(obj):
    print(json.dumps(obj, ensure_ascii=True, separators=(",", ":")), flush=True)


def near_ties():
    import numpy as np
    from memory_framework.hybrid_rank import _unit, rank_units

    rng = np.random.default_rng(76311359)
    dim = 768
    query = _unit(rng.normal(size=dim))
    axis = np.asarray(query)
    units = {}
    for i in range(3072):
        perpendicular = rng.normal(size=dim)
        perpendicular -= axis * np.dot(axis, perpendicular)
        perpendicular /= np.linalg.norm(perpendicular)
        if i < 7:
            wanted = .8 + i * .01
        elif i < 48:
            wanted = .5 + (i - 27) * np.spacing(.5) * 2
        else:
            wanted = rng.uniform(-.87, .40)
        raw = axis * wanted + perpendicular * math.sqrt(1 - wanted * wanted)
        unit = np.asarray(_unit(raw), dtype=np.float64)
        units[f"independent-{i:04}"] = memoryview(unit)
    assert len({bytes(u) for u in units.values()}) == len(units)
    standard = sorted([(math.fsum(a*b for a,b in zip(query,unit)), key)
                       for key, unit in units.items()], key=lambda row: (-row[0],row[1]))
    gap = standard[7][0]-standard[8][0]
    if not 0 < gap < 2e-14:
        raise ValueError(f"Boundary needs genuinely distinct near-ties: {gap}")
    outputs = []
    for omit, limit in [(None, 8), (standard[0][1], 8), (None, 20)]:
        expected = [{"id":k,"similarity":s} for s,k in standard if k != omit][:limit]
        actual = rank_units(query, units, omit, limit)
        if actual != expected:
            raise ValueError(f"Wrong near-tie shortlist {omit=} {limit=}")
        outputs.append(actual)
    return {"rows":len(units), "dimension":dim, "distinct_vectors":len(units),
            "eighth_ninth_gap":gap, "ordered_scores":outputs}


async def worker(args):
    cpu = pin()
    start = perf_counter()
    sys.path.insert(0,str(args.root.resolve()))
    from examples.formal_recall_benchmark import fixture, load_json
    from memory_framework import HybridRecall, MemoryBridge, MemoryStore, Scope
    adapter_path = (args.adapter_root or args.root) / "examples/exact_index_load.py"
    spec = importlib.util.spec_from_file_location("corpus_replay_adapter", adapter_path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)

    records, cases = fixture()
    ref = load_json(args.root / "examples/formal_recall_reference.json")
    vecs = load_json(args.vectors)
    provider = adapter.Replay(ref, records, cases, vecs)
    scope = Scope("load","486mem","synthetic","archive")
    class Capture(HybridRecall):
        async def search(self, *pargs, **kwargs):
            self.last_result = await super().search(*pargs, **kwargs)
            return self.last_result
    store_start = perf_counter()
    store = MemoryStore(args.db)
    store_ms = (perf_counter()-store_start)*1000
    engine = Capture(provider)
    bridge = MemoryBridge(store)
    send({"worker_ready_ms":(perf_counter()-start)*1000, "store_ms":store_ms, "cpu_index":cpu})
    try:
        for line in sys.stdin:
            msg = json.loads(line)
            phase = msg["phase"]
            if phase == "near_ties":
                send(near_ties())
                continue
            i = msg["i"]
            case = cases[i % len(cases)]
            insert_ms = 0
            provider.calls.clear()
            if phase == "inserts":
                # Make a *visible, indexable* new user source before the next query.
                # The held historical turn, question, cutoff and embedding stay fixed.
                tick = perf_counter()
                insert_id = f"recent-{i:04d}"
                record = records[(7*i+11) % len(records)]
                store.record_event(scope, kind="user_message", event_id=insert_id,
                                   occurred_at=f"2025-12-30T12:{i//60:02}:{i%60:02}+00:00",
                                   text=f"新增交谈{i:03d}｜" + record["text"])
                insert_ms = (perf_counter()-tick)*1000
            tick = perf_counter()
            output = await bridge.acall_tool(scope,"q-"+case["id"],"memory_recall",
                   {"intent":"evidence", "query":ref["queries"][case["id"]]["literal_query"],
                    "as_of":adapter.CUTOFF, "limit":8},
                   retriever=engine,task=case["task"],context=case["context"])
            end = perf_counter()
            snapshot = engine.last_result
            if phase != "inserts" and (provider.calls["archived_descriptions"] or
                                      provider.calls["replayed_vectors"] != 1):
                raise ValueError(("Unexpected archive re-encoding", dict(provider.calls)))
            ranked = {"lexical":[[v["id"],v["score"]] for v in snapshot["lexical"]],
                      "semantic":[[v["id"],v["similarity"]] for v in snapshot["semantic"]],
                      "ranked":[v["id"] for v in snapshot["ranked"]],
                      "review_candidates":[v["id"] for v in snapshot["review_candidates"]],
                      "public_ids":[v["event_id"] for v in output],
                      "public_sources_sha256":hashlib.sha256(json.dumps(
                            [(r["event_id"], r["text"]) for r in output],ensure_ascii=False,
                            separators=(",",":")).encode()).hexdigest()}
            if len(ranked["public_ids"])!=8 or not snapshot["complete"]:
                raise ValueError("Incomplete query")
            if phase == "inserts" and snapshot["eligible"] != 3073+i:
                raise ValueError(("Appended source missing from snapshot", snapshot["eligible"], i))
            send({"case":case["id"], "phase":phase, "wall_ms":(end-tick)*1000, "insert_ms":insert_ms,
                  "eligible":snapshot["eligible"],"indexed":snapshot["indexed"],
                  "provider_calls":dict(provider.calls),"result":ranked})
    finally:
        await engine.aclose()


def start_worker(root, db, vectors, adapter_root):
    cmd = [sys.executable, "-B", "-X", "utf8", str(PUBLIC), "--worker",
           "--root",str(root), "--db",str(db), "--vectors",str(vectors)]
    if adapter_root:
        cmd.extend(["--adapter-root",str(adapter_root)])
    start = perf_counter()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    ready = read(p)
    ready["spawn_to_ready_ms"] = (perf_counter()-start)*1000
    return p, ready


def read(p):
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"Benchmark worker ended, status {p.poll()}")
    return json.loads(line)


def request(p, phase, i=0):
    print(json.dumps({"phase":phase,"i":i}), file=p.stdin, flush=True)
    return read(p)


def stop(workers):
    for p in workers.values():
        p.stdin.close()
    for p in workers.values():
        status = p.wait()
        p.stdout.close()
        if status:
            raise RuntimeError(f"Worker exited with {status}")


def stats(values):
    return {"n":len(values), "p50_ms":round(median(values),3),
            "p95_ms":round(sorted(values)[math.ceil(.95*len(values))-1],3)}


def inspect_input(path):
    uri = path.resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        events = list(db.execute("SELECT scope,event_id,kind,occurred_at,text,redacted FROM events "
                                 "ORDER BY scope,event_id"))
        events_hash = hashlib.sha256(json.dumps(events,ensure_ascii=False,
                                                separators=(",",":")).encode()).hexdigest()
        compact = db.execute("SELECT 1 FROM sqlite_master WHERE name='method_units_f64'").fetchone()
        source = ("method_units_f64","unit") if compact else ("method_vectors","vector")
        schema, column = source
        rows = 0
        dig = hashlib.sha256()
        for key, encoder, blob in db.execute(
                f"SELECT event_id,encoder,{column} FROM {schema} ORDER BY event_id"):
            if not compact:
                values = struct.unpack(f"<{len(blob)//4}f",blob)
                norm = math.hypot(*values)
                blob = struct.pack(f"<{len(values)}d",*(x/norm for x in values))
            for value in (key.encode(),encoder.encode(),blob):
                dig.update(len(value).to_bytes(4,"little")); dig.update(value)
            rows += 1
    return {"schema":schema,"events":len(events),"source_sha256":events_hash,
            "vectors":rows, "ordered_unit_sha256":dig.hexdigest()}


def compare(args):
    roots = {"baseline":args.baseline,"candidate":args.candidate}
    output = {"rows":3072,"fixed_questions":12,"runs":[],
              "timing":"Per-request public memory_recall with recorded query vectors and fixed 0.5 weight. One process CPU per worker. Cold means fresh process and prebuilt index, OS caches warm. No remote model or Jina inference. Inserts add one visible, indexable source before each query; insertion latency recorded separately."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    sources = {"baseline":args.baseline_db or args.db,"candidate":args.db}
    if args.baseline_db:
        evidence = {name:inspect_input(path) for name,path in sources.items()}
        for key in ["events","source_sha256","vectors","ordered_unit_sha256"]:
            if evidence["baseline"][key] != evidence["candidate"][key]:
                raise ValueError(("Input differs",key))
        if evidence["baseline"]["vectors"] != 3072 or evidence["baseline"]["events"] != 3084:
            raise ValueError(("Incomplete fixture",evidence))
        output["input_check"] = evidence
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        paths = {}
        for name in roots:
            paths[name] = Path(tmp) / (name + ".sqlite")
            with (closing(sqlite3.connect(sources[name].resolve().as_uri()+"?mode=ro", uri=True)) as src,
                  closing(sqlite3.connect(paths[name])) as dst):
                src.backup(dst)
        for restart in range(args.cold):
            workers = {}
            names = list(roots) if restart%2==0 else list(roots)[::-1]
            try:
                for name in names:
                    workers[name], ready = start_worker(roots[name],paths[name],args.vectors,args.adapter_root)
                    row = request(workers[name],"cold", restart % 12)
                    output["runs"].append({"arm":name,"repeat":restart,**ready,**row})
                    row_expected = output["runs"][-2] if len(workers)==2 else None
                    if row_expected and row_expected["result"] != row["result"]:
                        raise ValueError((row["case"],"cold mismatch"))
                print(f"Cold pair {restart+1}/{args.cold} done", flush=True)
                if restart != args.cold-1:
                    continue
                for phase, samples in [("warm",args.warm),("inserts",args.inserts)]:
                    for i in range(samples):
                        pair = []
                        for name in (names if (i+i//12)%2==0 else names[::-1]):
                            row = request(workers[name],phase,i)
                            pair.append(row)
                            output["runs"].append({"arm":name,"repeat":i,**row})
                        if pair[0]["result"]!=pair[1]["result"]:
                            raise ValueError((phase,i,"two lanes or result mismatch"))
                        if (i+1)%12==0 or i+1==samples:
                            print(f"{phase}: {i+1}/{samples} paired",flush=True)
                if not args.skip_near_ties:
                    near = {n:request(workers[n],"near_ties") for n in names}
                    if near[names[0]]!=near[names[1]]:
                        raise ValueError("Near-boundary comparison failed")
                    output["near_ties"] = near[names[0]]
            finally:
                stop(workers)
    output["summary"]={}
    for phase in ("cold","warm","inserts"):
        output["summary"][phase]={}
        for name in roots:
            rows=[r for r in output["runs"] if r["arm"]==name and r["phase"]==phase]
            if not rows:
                continue
            k=["wall_ms"]
            if phase=="cold":
                k.extend(("store_ms","spawn_to_ready_ms"))
            if phase=="inserts":
                k.append("insert_ms")
            output["summary"][phase][name]={m:stats([r[m] for r in rows]) for m in k}
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(output["summary"],ensure_ascii=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--vectors", required=True, type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--baseline-db",type=Path)
    parser.add_argument("--adapter-root",type=Path)
    parser.add_argument("--skip-near-ties",action="store_true")
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--cold",type=int,default=4)
    parser.add_argument("--warm",type=int,default=24)
    parser.add_argument("--inserts",type=int,default=12)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--root",type=Path)
    args=parser.parse_args()
    if args.worker:
        asyncio.run(worker(args))
    else:
        compare(args)
