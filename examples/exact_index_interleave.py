"""Compare process-warm variants on each frozen question, rotating which runs first."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from exact_index_load import stats


def compare(args):
    workers, samples = {}, {}
    try:
        for name, root, db in args.variant:
            if name in workers:
                raise ValueError("Duplicate variant")
            command = [sys.executable, "-B", "-X", "utf8",
                       str(Path(__file__).with_name("exact_index_load.py")), "--phase", "paired_worker",
                       "--framework-root", root, "--db", db, "--vectors", str(args.vectors),
                       "--out", str(Path(db).with_suffix(".worker-unused"))]
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            workers[name] = proc
            if json.loads(proc.stdout.readline()) != {"ready": True}:
                raise ValueError(f"{name} failed its first warmup")
            samples[name] = {"wall_ms": [], "cpu_ms": [], "cpu_probe_ms": [], "ids": []}
        names = list(workers)
        for i in range(args.samples):
            rotation = (i + i // 12) % len(names)
            for name in names[rotation:] + names[:rotation]:
                proc = workers[name]
                print(i % 12, file=proc.stdin, flush=True)
                wall, ids, cpu, probe = json.loads(proc.stdout.readline())
                samples[name]["wall_ms"].append(wall)
                samples[name]["cpu_ms"].append(cpu)
                samples[name]["cpu_probe_ms"].append(probe)
                samples[name]["ids"].append(ids)
            if (i + 1) % 12 == 0:
                print(f"Completed {i + 1}/{args.samples} questions per variant", flush=True)
    finally:
        for proc in workers.values():
            proc.stdin.close()
        for proc in workers.values():
            proc.wait()
            proc.stdout.close()

    if any(proc.returncode for proc in workers.values()):
        raise RuntimeError("A paired benchmark worker failed")
    result = {"samples_per_variant": args.samples, "schedule": "one query per worker, rotating first position",
              "initial_order": names, "variants": {}}
    for name, data in samples.items():
        result["variants"][name] = {key: {"summary": stats(data[key]), "samples": [round(t, 2) for t in data[key]]}
                                    for key in ("wall_ms", "cpu_ms", "cpu_probe_ms")}
        result["variants"][name]["ordered_ids_sha256"] = hashlib.sha256(json.dumps(data["ids"]).encode()).hexdigest()
    if len({row["ordered_ids_sha256"] for row in result["variants"].values()}) != 1:
        raise ValueError("Variants disagreed on returned IDs or order")
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, row in result["variants"].items():
        print(name, row["wall_ms"]["summary"], row["cpu_ms"]["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", action="append", nargs=3, required=True, metavar=("NAME", "ROOT", "DB"))
    parser.add_argument("--vectors", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=48)
    compare(parser.parse_args())
