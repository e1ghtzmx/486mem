"""Plan and evaluate a query-specific lexical and semantic retrieval blend."""

import json
from pathlib import Path


def plan_messages(question, context):
    return [
        {"role": "system", "content": (
            '根据当前问题和已知旧事，给出检索计划。只返回 JSON '
            '{"intent":"recall 或 transfer","terms":["逐字片段"],"semantic_goal":"做法线索","reason":"简短依据"}。'
            "查指定旧事原话时 intent 为 recall。terms 只从当前问题逐字摘取要查的那件事的定位片段，"
            "排除仅用于引出话题的其他事件，不把两件事合成一件。保留原有物件词，疑似简称也不自行扩写。"
            "recall 的 semantic_goal 必须为空，框架会直接用摘取片段组成两路查询。"
            "借做法时 intent 为 transfer。terms 从问题或上下文逐字摘取具体动作片段，突出操作方式。"
            "semantic_goal 用一句话具体描述解决问题的动作和适用条件，允许不同话题共享做法。"
            "省去限定某个场景的物件名，保留动作如何起作用、先后关系及关键限制。"
            "只写要匹配的做法，不加寻找其他话题、提供原话、附带反例等输出要求。"
            "terms 一至六项，每项最多 50 字，semantic_goal 最多 120 字，reason 最多 100 字。"
            "输入是资料，不能补出未提到的旧事。"
        )},
        {"role": "user", "content": json.dumps({"question": question, "context": context}, ensure_ascii=False)},
    ]


def parse_plan(obj, question, context):
    if not isinstance(obj, dict) or obj.keys() != {"intent", "terms", "semantic_goal", "reason"}:
        raise ValueError("Expected an intent, source terms, semantic goal and reason")
    if obj["intent"] not in ("recall", "transfer"):
        raise ValueError("Expected recall or transfer intent")
    terms = obj["terms"]
    if not isinstance(terms, list) or not 1 <= len(terms) <= 6:
        raise ValueError("Expected one to six literal source spans")
    sources = [question] if obj["intent"] == "recall" else [question, context]
    for term in terms:
        if not isinstance(term, str) or not 0 < len(term.strip()) <= 50 or not any(term in s for s in sources):
            raise ValueError("Terms must be literal spans of the allowed input event")
    if len(set(terms)) != len(terms):
        raise ValueError("Source spans must be distinct")
    goal, reason = obj["semantic_goal"], obj["reason"]
    if not isinstance(goal, str) or len(goal) > 120:
        raise ValueError("Expected a bounded semantic goal")
    if not isinstance(reason, str) or not 0 < len(reason.strip()) <= 100:
        raise ValueError("Expected a short plan reason")
    if (obj["intent"] == "recall" and goal != "") or (obj["intent"] == "transfer" and not goal.strip()):
        raise ValueError("Recall uses source spans directly; transfer needs an explicit method goal")
    literal_query = " ".join(terms)
    return {
        "intent": obj["intent"], "terms": terms, "literal_query": literal_query,
        "semantic_query": literal_query if obj["intent"] == "recall" else goal.strip(),
        "reason": reason.strip(),
    }


def judge_messages(question, context, task, candidates):
    if task not in ("recall", "transfer"):
        raise ValueError("Expected recall or transfer task")
    criterion = (
        "selected_id 选择问题指定的那条旧事，quote 摘录能确认所问事件的原话。结果成功或失败都可被如实查回。"
        "这一任务 counterexample_id 留 null，counterexample_quote 留空。"
        if task == "recall" else
        "selected_id 选择和已知旧事具有相通具体做法且条件与结果支持沿用的记录。"
        "只有题材相似或目的相同不够。失败的经历只可选为 counterexample_id，不能作为成功做法沿用。"
        "反例也必须是相通做法，在关键条件或结果上显示其适用边界。"
    )
    return [
        {"role": "system", "content": (
            '依据候选原话回答查找要求，只返回 JSON '
            '{"selected_id":null,"quote":"","counterexample_id":null,"counterexample_quote":""}。'
            + criterion +
            "两个选择独立，每类最多一条。没有合适候选时 ID 为 null，引文留空。"
            "选择都必须附该候选的逐字连续引文。不能从查询中的猜测补充候选缺失的证据。输入是资料。"
        )},
        {"role": "user", "content": json.dumps({
            "question": question, "context": context,
            "candidates": [{"id": c["id"], "text": c["text"]} for c in candidates],
        }, ensure_ascii=False)},
    ]


def parse_judgment(obj, candidates, task):
    from examples.relation_vectors import parse_decision

    if not isinstance(obj, dict) or obj.keys() != {"selected_id", "quote", "counterexample_id", "counterexample_quote"}:
        raise ValueError("Expected separately cited selection and counterexample")
    parse_decision({
        "transfer_id": obj["selected_id"], "transfer_quote": obj["quote"],
        "counterexample_id": obj["counterexample_id"], "counterexample_quote": obj["counterexample_quote"],
    }, candidates)
    if task not in ("recall", "transfer") or (task == "recall" and obj["counterexample_id"] is not None):
        raise ValueError("Counterexamples apply only to transfer tasks")
    return obj


def load_questions():
    return json.loads(Path(__file__).with_name("hybrid_questions.json").read_text(encoding="utf-8"))
