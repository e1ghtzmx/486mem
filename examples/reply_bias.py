"""Isolated example: feedback temporarily changes two optional reply choices."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from memory_framework import MemoryStore, Scope


HALF_LIFE_MINUTES = 30
MAX_AGE_MINUTES = 120
MAX_BIAS = 0.30
CONDITIONS = {"removed": None, "recent": 5, "older": 70}
SEEDS = range(486, 494)


@dataclass(frozen=True)
class ReplyPlan:
    detail: str
    follow_up: str


def feedback_bias(store, scope, feedback_id, at):
    """Read a single host-annotated user reaction, scoped and as of the current turn."""
    bias = {"detail": 0.0, "follow_up": 0.0}
    event = store.get_event(scope, feedback_id) if feedback_id else None
    if not event or event["kind"] != "feedback" or event["metadata"].get("actor") != "user":
        return bias
    annotation = event["metadata"].get("reply_bias")
    if not isinstance(annotation, dict):
        return bias
    age = (at - datetime.fromisoformat(event["occurred_at"])).total_seconds() / 60
    if age < 0:
        return bias
    for axis in bias:
        direction = annotation.get(axis)
        kind = "temporary"  # The original integer annotations are short-lived.
        if isinstance(direction, dict):
            kind, direction = direction.get("kind"), direction.get("direction")
        if type(direction) is int and direction in (-1, 1):
            if kind == "lasting":
                bias[axis] = direction * MAX_BIAS
            elif kind == "temporary" and age < MAX_AGE_MINUTES:
                bias[axis] = direction * MAX_BIAS * 0.5 ** (age / HALF_LIFE_MINUTES)
    return bias


def plan_reply(store, scope, *, current_at, seed, scene_id, feedback_id=None,
               detail_mode=None, followup_mode=None):
    bias = feedback_bias(store, scope, feedback_id, current_at)
    random = Random(f"{seed}:{scene_id}")
    detail_draw, followup_draw = random.random(), random.random()
    return ReplyPlan(
        detail=detail_mode or ("expanded" if detail_draw < 0.55 + bias["detail"] else "brief"),
        follow_up=followup_mode or ("ask" if followup_draw < 0.40 + bias["follow_up"] else "omit"),
    )


def model_messages(current, plan, *, required=(), draft_optional=False):
    detail = {
        "brief": "正文用一句自然的话保留必要信息。",
        "expanded": "正文用两到四个完整句子展开，加入有用细节，遵守用户指定的格式。",
    }[plan.detail]
    question_mode = "ask" if draft_optional and plan.follow_up != "required" else plan.follow_up
    follow_up = {
        "omit": "follow_up 必须是空字符串。正文也不追加问题。",
        "ask": "在 follow_up 放一个紧扣具体内容的可选追问，以问号结尾。正文不带追问。",
        "required": "正文 answer 必须为空。只在 follow_up 问一个必要的澄清问题，点出候选，以问号结尾。"
                    "不要替用户决定，也不要声称已完成操作。",
    }[question_mode]
    anchors = ""
    if required:
        anchors = f"在 {_required_field(plan.follow_up)} 字段原样保留这些必要用语：" + "、".join(required) + "。"
    return [
        {"role": "system", "content": (
            '生成自然的中文回复，只输出 JSON 对象 {"answer":"正文","follow_up":"追问或空字符串"}。'
            "以用户当前消息为准，保留必要的事实和专名。没有依据时不编造信息。"
            + (detail if plan.follow_up != "required" else "") + follow_up + anchors
        )},
        {"role": "user", "content": current},
    ]


def _required_field(mode):
    return "follow_up" if mode == "required" else "answer"


def missing_required_words(reply, mode, required):
    """Check the body, or the sole question when the turn requires clarification."""
    return [word for word in required if word not in reply[_required_field(mode)]]


def select_followup(reply, mode, *, required=()):
    """Apply the plan to a checked draft while keeping the generated body intact."""
    missing = missing_required_words(reply, mode, required)
    if missing:
        raise ValueError(f"Missing required words in {_required_field(mode)}: {', '.join(missing)}")
    return {**reply, "follow_up": ""} if mode == "omit" else reply


def load_cases():
    path = Path(__file__).with_name("reply_bias_cases.json")
    return json.loads(path.read_text(encoding="utf-8"))


def build_trials(store, cases, seeds=SEEDS):
    """Replay the original host annotations."""
    cases = tuple(cases)
    annotations = {case["id"]: {case["dimension"]: case["direction"]} for case in cases}
    return _build_trials(store, cases, annotations, "reply-bias", seeds)


def _build_trials(store, cases, annotations, experiment, seeds):
    """Each matched condition has the same current message and local draws."""
    current_at = datetime.fromisoformat("2026-06-11T19:00:00+00:00")
    seeds = tuple(seeds)
    for case in cases:
        annotation = annotations.get(case["id"])
        for condition, age in CONDITIONS.items():
            # The isolated scopes represent alternate versions of the same conversation.
            scope = Scope("synthetic", experiment, "invented-user", f"{case['id']}-{condition}")
            feedback_id = None
            if age is not None and annotation:
                feedback_id = "earlier-feedback"
                store.record_event(
                    scope, event_id=feedback_id, kind="feedback", text=case["feedback"],
                    occurred_at=(current_at - timedelta(minutes=age)).isoformat(),
                    metadata={"actor": "user", "reply_bias": annotation},
                )
            for seed in seeds:
                yield {
                    "case": case, "condition": condition, "seed": seed,
                    "plan": plan_reply(
                        store, scope, current_at=current_at, seed=seed, scene_id=case["id"],
                        feedback_id=feedback_id, detail_mode=case.get("detail_mode"),
                        followup_mode=case.get("followup_mode"),
                    ),
                }


def main():
    with TemporaryDirectory(prefix="486mem-reply-bias-") as directory:
        store = MemoryStore(Path(directory) / "synthetic.sqlite3")
        cases = load_cases()
        trials = list(build_trials(store, cases))
    removed = {(row["case"]["id"], row["seed"]): row["plan"] for row in trials if row["condition"] == "removed"}
    changes = {
        condition: {
            axis: sum(
                row["condition"] == condition and row["case"]["dimension"] == axis
                and row["plan"] != removed[row["case"]["id"], row["seed"]]
                for row in trials
            )
            for axis in ("detail", "follow_up")
        }
        for condition in ("recent", "older")
    }
    print(json.dumps({"scenes": len(cases), "seeds": len(SEEDS), "planned_changes_vs_removed": changes},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
