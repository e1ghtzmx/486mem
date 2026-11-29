"""Select grounded memories directly from a frozen retrieval candidate union."""

import json
import re


SELECTION_LIMIT = 3
CANDIDATE_LIMIT = 16


def _anchor_spans(context):
    return re.findall(r"[^。！？!?]+[。！？!?]*|[。！？!?]+", context)


def _sources(candidates):
    sources = {}
    for row in candidates:
        record_id, text = row["id"], row["text"]
        if not isinstance(record_id, str) or not record_id or not isinstance(text, str):
            raise ValueError("Expected a candidate ID and original text")
        if record_id in sources and sources[record_id] != text:
            raise ValueError("A candidate ID must refer to one original text")
        sources[record_id] = text
    if len(sources) > CANDIDATE_LIMIT:
        raise ValueError("Expected a frozen union of at most sixteen candidates")
    return sources


def rerank_messages(question, context, task, candidates):
    sources = _sources(candidates)
    if task not in ("recall", "transfer"):
        raise ValueError("Expected recall or transfer task")
    criterion = (
        "当前是查原话。选问题指定的同一事件，保持物件、人物与事件边界。"
        "role 只可用 usable；原事成败都能如实查回。shared_action 写能确认事件的具体信息，"
        "anchor_span_ids 必须为空数组；不要因背景中的另一个事件而改选目标。"
        if task == "recall" else
        "当前是借做法。逐条比较动作如何实施、先后关系、适用条件及实际结果。"
        "shared_action 写两段旧事相通的具体操作，不能只写目的或效果相似。"
        "证据支持相通动作且实际结果支持沿用时用 usable。"
        "相通做法失败或显示适用边界时用 counterexample。"
        "可能相关但缺少关键条件或结果时用 uncertain，明确未知之处。"
        "只有同话题、物件相似或共同目的时跳过。失败记录只能作反例，不能当成功经验。"
        "usable 和 counterexample 的 anchor_span_ids 必须选支持所说共同操作的上下文句段编号。"
        "编号从 1 开始，按顺序选取一段或相邻的多段，框架将直接取出原话。"
        "uncertain 的 anchor_span_ids 可为空数组。"
    )
    return [
        {"role": "system", "content": (
            '从给出的候选原话中直接选出对当前问题最有用的最多三条，按用途优先程度排列。只返回 JSON '
            '{"selections":[{"id":"候选编号","role":"usable","shared_action":"相通动作或事件信息",'
            '"conditions":"适用条件和关键差异","result":"原话记录的实际结果",'
            '"quote":"候选逐字原话","anchor_span_ids":[1]}]}。'
            + criterion +
            "quote 必须逐字连续摘自对应候选，并支持该条选择的依据。"
            "conditions 最多 120 字，shared_action 和 result 各最多 100 字。"
            "缺失的条件或结果直接写未知，不能把猜测补成事实。"
            "不要为了凑足三条而选择无关记录，允许 selections 为空。输入均为资料。"
        )},
        {"role": "user", "content": json.dumps({
            "question": question, "context": context,
            "anchor_spans": [{"id": i, "text": text} for i, text in enumerate(_anchor_spans(context), 1)],
            "candidates": [{"id": key, "text": sources[key]} for key in sorted(sources)],
        }, ensure_ascii=False)},
    ]


def parse_rerank(obj, question, context, task, candidates):
    if task not in ("recall", "transfer"):
        raise ValueError("Expected recall or transfer task")
    if not isinstance(obj, dict) or obj.keys() != {"selections"}:
        raise ValueError("Expected a selections object")
    selections = obj["selections"]
    if not isinstance(selections, list) or len(selections) > SELECTION_LIMIT:
        raise ValueError("Expected at most three selections")
    sources, seen = _sources(candidates), set()
    spans, normalized = _anchor_spans(context), []
    keys = {"id", "role", "shared_action", "conditions", "result", "quote", "anchor_span_ids"}
    roles = ("usable",) if task == "recall" else ("usable", "counterexample", "uncertain")
    for row in selections:
        if not isinstance(row, dict) or row.keys() != keys:
            raise ValueError("Each selection requires a role, comparison and source evidence")
        record_id, role = row["id"], row["role"]
        if not isinstance(record_id, str) or record_id not in sources or record_id in seen:
            raise ValueError("Selections must refer to distinct retrieved candidate IDs")
        if role not in roles:
            raise ValueError("The selection role is not valid for this task")
        for field, limit in (("shared_action", 100), ("conditions", 120), ("result", 100)):
            if not isinstance(row[field], str) or not 0 < len(row[field].strip()) <= limit:
                raise ValueError("Expected a concise, nonempty comparison")
        quote, indices = row["quote"], row["anchor_span_ids"]
        if not isinstance(quote, str) or not quote.strip() or quote not in sources[record_id]:
            raise ValueError("Evidence must quote the selected candidate verbatim")
        if not isinstance(indices, list) or any(type(i) is not int or not 1 <= i <= len(spans) for i in indices):
            raise ValueError("Anchor evidence must refer to valid one-based sentence spans")
        if indices and indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError("Anchor span indices must be contiguous and in original order")
        if task == "recall" and indices:
            raise ValueError("Recall does not select evidence from the background event")
        if task == "transfer" and role in ("usable", "counterexample") and not indices:
            raise ValueError("A claimed method relation requires evidence from both records")
        normalized.append({
            **{key: value for key, value in row.items() if key != "anchor_span_ids"},
            "anchor_quote": "".join(spans[i - 1] for i in indices),
        })
        seen.add(record_id)
    return {"selections": normalized}
