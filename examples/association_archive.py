"""Compare a literal query with a model cue against one larger old-story archive."""

import hashlib
import json
from pathlib import Path

from .association import build_trials, load_cases


def build_archive_trials(store):
    extra = json.loads(Path(__file__).with_name("association_archive.json").read_text(encoding="utf-8"))
    cases = []
    for case in load_cases():
        archive = [*case["useful"], *case["decoy"], *extra[case["id"]]]
        identifiers = {
            item["id"]: "e-" + hashlib.sha256(f"{case['id']}\0{item['id']}".encode()).hexdigest()[:16]
            for item in archive
        }
        if len(set(identifiers.values())) != len(archive):
            raise ValueError(f"Duplicate archive event in {case['id']}")
        cases.append({
            "id": case["id"], "recent": case["recent"], "original": case["original"], "changed": case["changed"],
            "expanded": [{"id": identifiers[item["id"]], "text": item["text"]} for item in archive],
            "expected": {goal: [identifiers[item] for item in expected]
                         for goal, expected in case["expected"].items()},
        })
    yield from build_trials(store, cases, conditions=("expanded",))
