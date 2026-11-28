"""Replay model-assisted feedback with the standalone reply-style cases."""

import json
from pathlib import Path

from memory_framework.reply_feedback import AXES, feedback_messages, parse_feedback, validate_feedback

from .reply_bias import SEEDS, _build_trials


def port_legacy_case(case):
    """Use the original hand labels only as expected outputs in replay."""
    return {**case, "expected": {
        axis: {"kind": "temporary", "direction": case["direction"]}
        if case["dimension"] == axis else {"kind": "none", "direction": 0}
        for axis in AXES
    }}


def load_feedback_cases():
    path = Path(__file__).with_name("reply_feedback_cases.json")
    return json.loads(path.read_text(encoding="utf-8"))


def build_recognized_trials(store, cases, recognized_by_case, seeds=SEEDS):
    """Replay the same checked annotation across time, or leave it out altogether."""
    cases = tuple(cases)
    annotations = {}
    for case in cases:
        case_id = case["id"]
        annotation = recognized_by_case.get(case_id)
        if annotation is not None:
            annotation = validate_feedback(annotation, case["feedback"])
            if any(value["kind"] != "none" for value in annotation.values()):
                annotations[case_id] = annotation
    return _build_trials(store, cases, annotations, "reply-feedback", seeds)
