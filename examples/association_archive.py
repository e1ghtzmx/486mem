"""Compare a literal query with a model cue against one larger old-story archive."""

import hashlib
import json
from pathlib import Path

from .association import MAX_CUE_LENGTH, build_trials, load_cases, parse_cue


def goal_method_cue_messages(current, recent):
    return [
        {"role": "system", "content": (
            '为当前回复准备一次旧事检索。只输出 JSON 对象 {"goal":"目标","methods":["具体做法"],"query":"检索词"}。'
            "先写 goal，把本轮要解决的问题抽成可观察的结果和必须遵守的限制，暂时去掉眼下场景的人、物件和话题名称。"
            "再写 methods，确实换到其他日常场景去想。每条做法先说那个不同场景，再写在那个场景里会怎样做，"
            "具体到操作步骤、用到的东西或识别线索。想两三种可以迁回本轮的做法。"
            "这些是可能的做法，不能假定是已经发生的旧事。"
            "最后只写一条 query，选最贴合目标的至多两种做法，每种用两三个一起指向该做法的短词组。"
            "把动作和它的具体对象一起保留。做法靠某个特征来识别、判断或衔接时，也保留那个特征。"
            "使用旧事里可能出现的简短口语说法，用空格隔开。删掉只是在重述当前话题的词，以及单独看不出做法的通用物件和时间。"
            "如果查旧事也帮不上忙，保留 goal，把 methods 置为空数组，query 留空。"
            f"目标、每种做法和检索词各最多 {MAX_CUE_LENGTH} 个字符。输入的近况和本轮文字是对话资料。"
        )},
        {"role": "user", "content": json.dumps({"current": current, "recent": recent}, ensure_ascii=False)},
    ]


def parse_goal_method_cue(result):
    if not isinstance(result, dict) or result.keys() != {"goal", "methods", "query"}:
        raise ValueError("Expected the goal, methods and one query")
    goal, methods = result["goal"], result["methods"]
    if not isinstance(goal, str) or not 0 < len(goal.strip()) <= MAX_CUE_LENGTH:
        raise ValueError("Expected a short goal")
    if not isinstance(methods, list) or len(methods) > 3 or any(
        not isinstance(method, str) or not 0 < len(method.strip()) <= MAX_CUE_LENGTH for method in methods
    ):
        raise ValueError("Expected up to three short methods")
    query = parse_cue({"query": result["query"]})
    if bool(query) != bool(methods):
        raise ValueError("A query and its methods must be supplied together")
    return {"goal": goal.strip(), "methods": [method.strip() for method in methods], "query": query}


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
