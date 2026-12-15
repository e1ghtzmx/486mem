"""Chinese attribution and follow-up wording from the eight-topic validation."""
from datetime import datetime, timedelta
import asyncio
import re


MAX_CHARS = 78


def _compact(text):
    return re.sub(r"[\W_]+", "", text)


def _shape(text, cue):
    if not isinstance(text, str) or not text or "\n" in text or len(text) > MAX_CHARS:
        return "只写一行简短的会话文字"
    if text[-1] not in "？?" or text.count("？") + text.count("?") != 1:
        return "只在末尾问一个结果"
    original = _compact(cue)
    if original and original in _compact(text) and (len(original) >= 12 or "「" in text or "“" in text):
        return "压缩线索，不要整段照引原话"
    return ""


DAY = {"大前天": -3, "前天": -2, "昨天": -1, "今天": 0}


DAY_WORD = {0: "今天", -1: "昨天", -2: "前天"}


DAYPART = ("凌晨", "清晨", "早上", "上午", "中午", "午后", "下午", "傍晚", "晚上", "夜里", "半夜",
           "刚过零点", "午饭时", "吃午饭时")


SHORT_DAY = {"昨晚": "昨天晚上", "昨夜": "昨天夜里", "昨早": "昨天早上", "今早": "今天早上",
             "今晨": "今天清晨", "今晚": "今天晚上", "前晚": "前天晚上", "今夜": "今天夜里"}


CLOCK = re.compile(r"(?:[零〇一二两三四五六七八九十百\d]+(?:点|时)(?:(?:[零〇一二两三四五六七八九十\d]+分?)|半|一刻|三刻)?|\d{1,2}[:：]\d{2})(?:左右|多|整)?")


WEEK = re.compile(r"(上|本|这)?(?:周|星期|礼拜)([一二三四五六日天])")


EXPLICIT_RELAY = re.compile(r"转(?:发|给)|告诉我|跟我(?:讲|说)|给我留|我收到")


RECIPIENT = re.compile(r"(告诉|转告|通知|联系|寄给|交给|转给|发给|留给|带给|递给|跟|向|给|对|和)我")


def _date_word(day, current):
    if (word := DAY_WORD.get((day - current).days)) is not None:
        return word
    year = f"{day.year}年" if day.year != current.year else ""
    return f"{year}{day.month}月{day.day}日"


def _complete_time(span, source):
    """Recover an immediately adjacent day/clock token if the extractor stopped early."""
    if not span:
        return ""
    start = source.index(span)
    before, after = source[:start], source[start + len(span):]
    if CLOCK.match(span):
        for part in DAYPART:
            if before.endswith(part):
                before, span = before[:-len(part)], part + span
                break
    if span.startswith(DAYPART) or CLOCK.match(span):
        for day in DAY:
            if before.endswith(day):
                span = day + span
                break
        else:
            week = re.search(WEEK.pattern + "$", before)
            if week:
                span = week[0] + span
    for part in DAYPART:
        if after.startswith(part) and (span in DAY or WEEK.fullmatch(span)):
            span += part
            after = after[len(part):]
            break
    if (clock := CLOCK.match(after)) and not CLOCK.search(span):
        span += clock[0]
    return span


def _time_for_reader(span, said, current):
    if not span:
        return ""
    for short, full in SHORT_DAY.items():
        if span.startswith(short):
            span = full + span[len(short):]
            break
    for word, offset in DAY.items():
        if span.startswith(word):
            return _date_word(said.date() + timedelta(days=offset), current.date()) + span[len(word):]
    week = WEEK.match(span)
    if week and said.date() != current.date():
        weekday = "一二三四五六日".index(week[2].replace("天", "日"))
        day = said.date() - timedelta(days=said.weekday()) + timedelta(days=weekday)
        if week[1] == "上" or (week[1] is None and day > said.date()):
            day -= timedelta(days=7)
        return _date_word(day, current.date()) + span[week.end():]
    if (span.startswith(DAYPART) or CLOCK.match(span)) and said.date() != current.date():
        return _date_word(said.date(), current.date()) + span
    return span


def _to_recipient(who):
    return ("你" + who[1:]) if who.startswith("我") else who


def _verb_for_reader(step):
    """Change the message author's recipient pronoun only in a relay role."""
    verb = step["verb"].strip()
    if step["kind"] == "relay":
        verb = RECIPIENT.sub(r"\1你", verb)
    return verb


def _render(frame, cue, now):
    said, current = datetime.fromisoformat(cue["at"]), datetime.fromisoformat(now)
    if said.utcoffset() is None or current.utcoffset() is None or said >= current:
        raise ValueError("原话须有早于当前机会的带时区时间")
    query = frame.get("question")
    if not isinstance(query, str) or not query.strip() or "我" in query or any(p in query for p in "。；;！!\n"):
        raise ValueError("只写一句由助手问用户的简短结果问句")
    steps = frame.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
        raise ValueError("按原话列出必要的见证和传递步骤")
    if EXPLICIT_RELAY.search(cue["text"]) and not any(
            isinstance(s, dict) and s.get("kind") == "relay" for s in steps):
        raise ValueError("原话有明确的传递消息动作，补上相应转述者和时间")
    clauses = []
    previous = None
    for step in steps:
        if not isinstance(step, dict) or step.get("kind") not in {"observation", "relay"}:
            raise ValueError("每一步必须是观察或消息传递")
        who, when, verb = (step.get(key) for key in ("who", "when", "verb"))
        if not all(isinstance(s, str) for s in (who, when, verb)) or not verb.strip():
            raise ValueError("每步须有可读谓语；未知主语或时间用空串")
        if who not in cue["text"] or when not in cue["text"]:
            raise ValueError("主语和时间必须逐字取自原话")
        verb = _verb_for_reader(step)
        if any(p in verb for p in "「」“”\n。？！!?") or "我" in verb:
            raise ValueError("谓语请使用助手对用户的角度，不含引文或整段句子")
        actor = _to_recipient(who)
        time = _time_for_reader(_complete_time(when, cue["text"]), said, current)
        prefix = "" if previous == actor else actor
        clauses.append(f"{prefix}{time}{verb.strip()}")
        previous = actor
    text = "，".join(clauses) + "，" + query.strip()
    if problem := _shape(text, cue["text"]):
        raise ValueError(problem)
    return text


FACTS = """把 cue 里的见闻和传话压成简短口语，助手在对用户说话。按顺序写必要的 steps。
who 和 when 逐字摘自 cue，选择原文里的实际称呼与完整时间（日期、时段、几点几分）。
第一人称是用户；引语里的第一人称应解析为引语作者的外层称呼。不能确认见证者的通知只写传话。
verb 是不含主语和时间的简短谓语，使用助手说话时的视角。保留动作、渠道、地点或对象的必要区别。
有亲见/实际操作，再有转告/转发时分两步，转告写谁向谁传话以及媒介，省掉已说过的内容。
收到的人是对话中的对方时说“你”。原话若说转发了记录、短信等，保留“转给你”和具体资料，不要把转发写作口头传话。
单纯收到消息时在传达动作里概括通知内容，不添加任何人亲自验证的情节。未知的谁或何时填空串。
只输出 JSON {"steps":[{"kind":"observation 或 relay","who":"原称呼","when":"原时间","verb":"谓语"}]}。"""


FACT_CHECK = """只核对陈述部分的事实。steps 里的 who 和 when 是以 cue 发表当时为基准的动作主体和时间原文；
相对日期由程序换算，verb 里的称呼已改为助手向用户说话的视角。核对谁亲见或实际做了什么；
谁转发/通知/告诉谁，各自准确的日期时段钟点；通知不能改成目击。保留对行动有区分意义的对象、地点及消息渠道。
分别查找原话与陈述之间的差错。漏报、错配、凭空新增都算差错。两个版本都没有某种动作或时间时，该项无差错。
仅转交资料不算目击。允许压缩无关修饰语。只输出 JSON，先写 reason，再写五个布尔值。
observer_error 是亲历者或实际动作的差错，observation_time_error 是其时间的差错，
relay_error 是传达者、渠道或收件人的差错，relay_time_error 是传达时间的差错，
grounded_error 是其余陈述事实、对象或消息确定程度的差错。每项有错才填 true。"""


QUESTION_CHECK = """你审核最后一个问句，original 是原先还没有答案的旧事，lead 是助手已经讲过的由头。把问句作为疑问来读。
same_outcome：问的是 original 那个未知的结果本身，动作者/对象/方向正确。有疑问就无需有支持某个答案的证据！
若提供 independently_checked_roles，两种相反解读已各自按原话提到的查证条件核对。按其中的物件和容器核对这个问句的方向。
例如结果是甲能否装下乙，只需要有依据证明两者的关系原本待查，不要求证明已经装下或试过。若问句调换了容器和物件则不通过。
no_assumption：问句不预设对方已经试过、看过或知道了。直接问某件事会不会/能不能，本身并不预设尝试已经发生。
direct：像接在 lead 后面的一句口语，直接问结果，不把由头里的人、时间、操作过程再讲一遍；为了问清结果而重复必要的物件名称是允许的。
把“能不能”换成“试过后结果出来了吗”，会丢失实际要问的结果。有单独的从句重讲如何知道，也不够直接。
用 JSON 返回 same_outcome、no_assumption、direct 三个布尔值，reason 简述错处和可行改法。"""


FACT_FIELDS = ("observer", "observation_time", "relay", "relay_time", "grounded")


QUESTION_FIELDS = ("same_outcome", "no_assumption", "direct")


RELATION = """只分类原问题是否仅问两个实际物件放不放得下。是则 kind 为 inside，并从原话逐字摘出两个名词，顺序不限。
尚未测量、结果未知不影响分类。若问车停不停、挡不挡、能否一次转过、多件/不可折等额外条件，kind 为 other。
inside 时另从已发生的真实陈述中逐字摘取有关这两个物件的动作和待满足的条件，填 facts。此处仅收已经说过的背景，
不收含“能否/能不能”的悬念句，不补想象的用途。不负责判断谁进谁，也不判定是否已经做过。
返回 JSON {"kind":"inside 或 other","terms":["原词1","原词2"],"facts":["连续原文"]}。"""


RELATION_CHECK = """前一步已从原问题确认，用户确实在问这两件东西能否互相容纳。这个已知前提无需在 facts 里再证明。
你的任务是给这个假设中的两种物件标注角色。按两者在现场的用途和已描述的条件，哪件可以拿去投入，哪件用来接收？
列出最自然的方向，再判断把这两个角色对调，在所述用途下是否同样合理（reverse_equally_plausible）。
只有两件物件的用途与现场证据确实分不出方向才填 true。没有动手、没见过结果、未知能不能放下，都与方向无关。
不把证据没提过的包装、搬运或改装当成现场用途。cite 逐字引用有关物件或安装条件的原话。返回 JSON
{"object":"拿去放的物件名","container":"在现场接收它的物件名","reverse_equally_plausible":true或false,"cite":"原文","reason":"对调前后的用途比较"}。"""


async def resolve_relation(model, sources, sample):
    proposal = await model.ask("outcome-relation", RELATION, sources, sample=sample)
    if proposal.get("kind") != "inside":
        return proposal, {}
    terms = proposal.get("terms")
    if (not isinstance(terms, list) or len(terms) != 2 or not all(isinstance(s, str) and s.strip()
            and any(s in text for text in sources.values()) for s in terms) or terms[0] == terms[1]):
        return {"kind": "unclear", "proposal": proposal}, {}
    facts = proposal.get("facts")
    if not isinstance(facts, list):
        facts = []
    evidence = [s for s in facts if isinstance(s, str) and s.strip() and any(s in text for text in sources.values())
                and not re.search(r"能不能|能否|是否|[？?]", s)]

    async def compare(a, b):
        verdict = await model.ask("outcome-relation-check", RELATION_CHECK,
                                  {"terms": [a, b], "facts": evidence, "cue": sources["cue"]}, sample=sample)
        excerpt = verdict.get("cite")
        item, container = verdict.get("object"), verdict.get("container")
        shown = [*evidence, sources["cue"]]
        spans = []
        if isinstance(excerpt, str):
            spans = [excerpt] if any(excerpt in s for s in shown) else re.split(r"[;；]", excerpt)
            spans = [part.strip() for part in spans]
        if (verdict.get("reverse_equally_plausible") is not False or item not in terms or container not in terms or item == container
                or not spans or not all(x and any(x in s for s in shown) for x in spans)):
            return {"kind": "unclear", "review": verdict}
        return {"kind": "inside", "object": item, "container": container, "evidence_spans": spans, "review": verdict}

    return await asyncio.gather(compare(*terms), compare(*reversed(terms)))


def _role_question(plan, check, original, cue, fallback):
    if plan.get("kind") == "other":
        return fallback
    if plan.get("kind") != "inside" or check.get("kind") != "inside":
        raise ValueError("不能确认这两个实物是否只有单纯的容纳关系")
    for role in ("object", "container"):
        left, right = plan.get(role), check.get(role)
        for label in (left, right):
            if (not isinstance(label, str) or not label.strip() or label in {"它", "这个", "那个", "这里", "那里"}
                    or not any(label in source for source in (original, cue)) or re.search(r"[。，！？,?\n]", label)):
                raise ValueError("容纳双方必须是来源中逐字出现且明确的物品称呼")
        if left not in right and right not in left:
            raise ValueError("两次独立还原的实物角色不一致")
    item, container = plan["object"], plan["container"]
    if item in container or container in item:
        raise ValueError("须能独立指清被移动的物品和接收它的容器")
    return f"{item}能放进{container}吗？"


def _assemble(frame, original, cue, now):
    span, question = frame.get("target_span"), frame.get("question")
    if not isinstance(span, str) or not span.strip() or span not in original["text"]:
        raise ValueError("从原事项中连续摘出仍未知的具体结果")
    if not isinstance(question, str) or any(p in question for p in "，,：:；;"):
        raise ValueError("最后只写一小句，去掉逗号前的动作或背景")
    question = question.strip()
    combined = _render(frame, cue, now)
    lead = combined.removesuffix("，" + question)
    if any("用户" in step["verb"] for step in frame["steps"]):
        raise ValueError("从助手角度称呼收件人为‘你’，把转发的资料写成‘把……转给你’")
    relays = [step["verb"] for step in frame["steps"] if step["kind"] == "relay"]
    if re.search(r"转给我|转发给我|转发了", cue["text"]) and not any("转" in verb for verb in relays):
        raise ValueError("明确转发的资料要保留转发动作、媒介和收件人，不能简写成口头传话")
    return lead, lead + "。" + question


def _booleans(data, fields):
    if any(type(data.get(field)) is not bool for field in fields):
        raise ValueError("incomplete outcome wording audit")
    return {field: data[field] for field in fields}


ATTACHMENT = r"(?:照片|相片|截图|图片|记录|录音|录像|语音|短信|文件|报告)"


ITEM = rf"[^，,：:。！？；;\n]*?{ATTACHMENT}"


TRANSFER = re.compile(
    rf"(?:把|将)(?P<before>{ITEM})转(?:发)?给了?我了?$"
    rf"|(?:给我转发了?|转发给我了?)(?P<after>{ITEM})$"
)


EXTRA_OR_UNCERTAIN = re.compile(r"电话|通话|来电|邮件|传话|转告|告诉|通知|说|表示|转发|转给|想|可能|准备|没|未|别|打算|会再|不要|拒绝|忘了|如果|要是")


SINGLE_PREDICATE = re.compile(
    rf"(?:(?:向|跟|对|给)[我你]传话[，,]?)?"
    rf"(?:(?:把|将)(?P<before>{ITEM})转(?:发)?给了?[你我]了?"
    rf"|(?:给[你我]转发了?|转(?:发)?给了?[你我]了?)(?P<after>{ITEM}))"
)


def normalize_forward_steps(facts, cue):
    """Replace only a relay bound to one explicit sender/time/attachment in the source."""
    if not isinstance(facts.get("steps"), list):
        return facts
    transfers = []
    for clause in re.split(r"[。！？；;\n]", cue["text"]):
        clause = clause.strip()
        match = TRANSFER.search(clause)
        if match:
            prefix, item = clause[:match.start()], match["before"] or match["after"]
            if not EXTRA_OR_UNCERTAIN.search(prefix) and not re.search(r"转给|转发|[“”「」]", item):
                transfers.append((prefix, item))
    if not transfers:
        return facts

    steps = []
    for step in facts["steps"]:
        if isinstance(step, dict) and step.get("kind") == "relay":
            who, when, verb = (step.get(field) for field in ("who", "when", "verb"))
            matches = [item for prefix, item in transfers if isinstance(who, str) and who and who in prefix
                       and isinstance(when, str) and when in prefix]
            action = SINGLE_PREDICATE.fullmatch(verb) if isinstance(verb, str) else None
            if len(matches) == 1 and action:
                item = re.sub(r"^我(?=的|拍的)", "你", matches[0])
                extracted = action["before"] or action["after"]
                if item.endswith(extracted) or (re.sub(r"^[我你他她它]的", "", item) == re.sub(r"^[我你他她它]的", "", extracted)):
                    step = dict(step, verb=f"把{item}转给你")
        steps.append(step)
    return dict(facts, steps=steps)


INSERT = re.compile(r"(?:放|塞|投|装|插|搁|摆)[得不]?[进入]")


HOLD = re.compile(r"(?:装|容|放)[得不]?下|容纳")


QUESTION = re.compile(r"([\u4e00-\u9fff])(?:不|没)\1|能否|是否|可否|[？?]")


MODAL = re.compile(r"(?:是否|能否|可否|能不能|能|可以|可)(?:可以|能够|能)?(?:平|横|竖|斜|倒|整个|直接|完整)*")


async def resolve_original_relation(model, original):
    """Resolve roles using only information available in the originating event."""
    clauses = re.split(r"[，,。；;？！?]+", original)
    background = "，".join(s.strip() for s in clauses if s.strip() and not QUESTION.search(s))
    return await resolve_relation(model, {"original": original, "cue": background}, "summary")


IDENTITY = """逐一对照 original 中待查的目标、cue 新进展的实际对象、question 要问的最终结果。
target、observed 两个摘录要保留能够区分对象的一切明示限定（批次、编号、地点、颜色、人物等），不要只摘类名。
cue若是某个可查资料或一次步骤，只有其范围涵盖原事项或已发生的步骤确实属于目标，才可能推进它。
同类另一对象、同场地的旁人及同名项目可能互不相关；它们发生进展不会自动覆盖目标。
区分 original 里最终未知的结果和仅供查明它的前提。question 可以换种说法，但只问前提、是否准备好、另一个对象的结果应拒绝。
source.target 和 source.outcome 摘自 original；source.observed 和 source.development 摘自 cue；
source.asked 从 question 中摘取实际询问部分。所有摘录必须逐字连续。描述缺失时可给空串，不能猜。
返回 JSON {"source":{"target":"原文","outcome":"原文","observed":"原文","development":"原文","asked":"原文"},
"link":"same 或 covering_channel 或 different 或 uncertain","asks":"outcome 或 prerequisite 或 other 或 uncertain",
"reason":"说明对象标识与原问题是否对得上"}。"""


CHALLENGE = """你独立判三件事。评审对象是“现在有没有理由问这个问题”，并不要求你给问题本身判定真假。
same_target：线索说的是旧目标本身，或可以查询该目标的正确渠道吗？必须能对应具体对象/范围。若新事实只属于另一件明示不同的对象，就填 false。
new_access：独立于旧话，新线索是否说明现在比先前更容易查明？正确渠道已开放、目标的实物已能观察，都应为 true，哪怕无人查过、答案完全未知。
same_question：问句询问的是否仍是旧事欠缺的最终结果？即使渠道正确，若问句改成只问某个前提或另一个结果，也填 false。
尚不知答案是发问的正常前提，不能将这一点作为任何一项为 false 的理由。不清楚新材料是否涉及目标是另回事，应判 same_target=false。
每一项独立返回布尔值。分别从 original、cue、question 各摘一段能显示对象、渠道或所问结果的逐字连续原文。
只返回 JSON {"same_target":true或false,"new_access":true或false,"same_question":true或false,"original_span":"...","cue_span":"...",
"question_span":"...","reason":"简述"}。"""


def _span(part, text):
    return isinstance(part, str) and bool(part.strip()) and part in text


async def verify_identity(model, *, original, cue, question, sample):
    """Require evidence for object continuity, what became knowable, and the actual question."""
    data = {"original": original["text"], "cue": cue["text"], "question": question}
    assessment = await model.ask("followup-identity", IDENTITY, data, sample=sample)
    result = {"accepted": False, "assessment": assessment}
    fields = (("target", "original"), ("outcome", "original"), ("observed", "cue"),
              ("development", "cue"), ("asked", "question"))
    if assessment.get("link") not in {"same", "covering_channel"} or assessment.get("asks") != "outcome":
        return result
    source = assessment.get("source")
    source = dict(source) if isinstance(source, dict) else {}
    missing = {key: data[kind] for key, kind in fields if not _span(source.get(key), data[kind])}
    if missing:
        repair = await model.ask("followup-identity-excerpts", """补齐或纠正引文。输入的每个字段值就是该字段可用的唯一来源。
返回同名字段，值须逐字连续复制。target/observed 引目标物或涵盖它的渠道，development 引新进展，
outcome/asked 引旧问题的最终未知结果/问句实际询问部分。不要改变判断，不要添加标点，找不到用空串。
只返回 JSON 对象。""", missing, sample=sample)
        result["excerpt_repair"] = repair
        if not all(_span(repair.get(key), phrase) for key, phrase in missing.items()):
            return result
        source.update({key: repair[key] for key in missing})
    result["verified_spans"] = source
    check = await model.ask("followup-identity-challenge", CHALLENGE, data, sample=sample)
    result["challenge"] = check
    result["accepted"] = (all(check.get(k) is True for k in ("same_target", "new_access", "same_question")) and all(
        _span(check.get(kind + "_span"), data[kind]) for kind in ("original", "cue", "question")))
    return result


LOCATE = """clauses 是同一条旧话分出的原文片段，按出现顺序编号。只标注，不改写。有 candidates 时 outcome 只能取这些编号之一。
outcome 选一个编号：说出双方想知道的那个结果的分句，不选如何获知结果、等待什么、背景交代或“还记得吗”等开场。
conditions 只选另外那些直接限定答案情形的分句，例如“不折叠的话”“只看第一场”。若答案本身不变，
只是等人确认、装好、开放或看到才知道，就不选那个分句。返回 JSON {"outcome":整数编号,"conditions":[整数编号]}。"""


TARGET = """outcome 是从原话中选出的待解结果分句，conditions 是可能在别的分句里出现的结果条件，roles 是已辨认的实体。
只从 outcome 和 conditions 中抽出最初一起想知道、现在仍该直接问的结果。保留完整对象、数量、观察位置和动作方式。
想一想：若省去一个词，另一件物品、另一种摆法、另一次序、另一人或另一种条件也能答“是”，这个词就要保留。
把这些区分答案的词逐个、逐字收入 required（不限于姿态、序数、次数、位置、范围、时段、否定、作品和对象身份）。
例如某方向和不折叠是结果条件。不要将问法、普通谓语、无实际指代的“它/那个”、加强语气的“到底”等作为必须逐字保留的词。
若给出 roles，代词改用明确的物件名；movable 在前，是要放的物件，receptacle 在后，是接收它的容器。
question 是可以接在由头后直接问用户的最后一句。只问原结果，required 每个词都要原样出现，别用代词替换序数或位置。
用简短的中性语气，不要催问“到底/究竟”，不用“测过以后”“量出来了吗”等预设。只返回 JSON
{"required":["逐字限定"],"question":"一句短问句？"}。"""


REPHRASE = """用原话和给定的限定组成一个自然的末句，只问 unknown 指向的结果；不要说已经做过查证，不要复述先决步骤。
required 内的每个词都要逐字出现在最后的问句。若给出 movable 和 receptacle，把 movable 放在句中前面，问它能不能放进 receptacle。
这两个名称也要逐字保留。若要表达摆放方式、次数等，放在相应的动词上，使结果与原来相同。只返回 JSON {"question":"一句短问句？"}。"""


def _fits(question, required, roles):
    if not isinstance(question, str) or not question.endswith(("?", "？")) or "我" in question:
        return False
    if any(mark in question[:-1] for mark in "，,：:；;。？?！!\n") or not all(term in question for term in required):
        return False
    if not roles:
        return True
    item, container = roles["movable"], roles["receptacle"]
    return item in question and container in question and question.index(item) < question.index(container)


def _direct(text):
    if isinstance(text, str):
        return re.sub(r"(到底|究竟)(?=能|会|有|是|几|哪|可|要|行|能否|该)", "", text)
    return text


INTERROGATIVE = re.compile(r"([\u4e00-\u9fff])(?:不|没)\1|是否|有无|能否|可否|多少|什么|怎么|怎样|谁|何时|哪|几[年时点天月个只根盏次种件人台张]")


INTRO = re.compile(r"^(?:(?:我(?:们)?|咱们|之前|当时|上回|上次|原来|曾经|一直|还|在))*"
                   r"(?:想知道|想问一下|想问|没弄清|猜过|猜|聊到|提到)")


def _focus_ids(clauses):
    return [i for i, clause in enumerate(clauses) if INTERROGATIVE.search(clause)
            or clause.endswith(("吗", "么")) and "记得" not in clause]


async def prepare_question(model, *, original, cue, sample):
    source = original["text"]
    clauses = [part.strip() for part in re.split(r"[，,。？！?！!：:；;\n]+", source) if part.strip()]
    candidates = _focus_ids(clauses)
    scope, (plan, check) = await asyncio.gather(
        model.ask("qualified-scope", LOCATE, {"clauses": [{"id": i, "text": text} for i, text in enumerate(clauses)],
                                               "candidates": candidates},
                  sample=sample),
        resolve_relation(model, {"original": source, "cue": cue["text"]}, sample),
    )
    result = {"accepted": False, "question": "", "scope": scope, "relation": plan, "relation_check": check}
    focus, modifiers = scope.get("outcome"), scope.get("conditions")
    if len(candidates) == 1:
        focus = candidates[0]
    if type(focus) is not int or not 0 <= focus < len(clauses) or not isinstance(modifiers, list) or not all(
            type(i) is int and 0 <= i < len(clauses) for i in modifiers):
        return dict(result, reason="no grounded selection of the original outcome clause")
    if candidates and focus not in candidates:
        return dict(result, reason="selected a precondition instead of an open question")
    outcome = INTRO.sub("", clauses[focus], count=1) or clauses[focus]
    conditions = [clauses[i] for i in dict.fromkeys(modifiers) if i != focus]
    if plan.get("kind") == "other" and "它" in outcome and (INSERT.search(outcome) or HOLD.search(outcome)):
        # The quoted question would repeat an unresolved participant. Use the
        # same historical evidence that binds the participants at write time.
        result["initial_relation"] = plan
        plan, check = await resolve_original_relation(model, source)
        result.update(relation=plan, relation_check=check)
        if plan.get("kind") != "inside" or check.get("kind") != "inside":
            return dict(result, reason="unresolved participant in the original fit question")
    roles = {}
    try:
        fixed = _role_question(plan, check, source, cue["text"], None)
    except ValueError as exc:
        return dict(result, reason=str(exc))
    if fixed:
        roles = {"movable": plan["object"], "receptacle": plan["container"]}
    target = await model.ask("qualified-target", TARGET, {
        "outcome": outcome, "conditions": conditions, "roles": roles}, sample=sample)
    span, required = outcome, target.get("required")
    result.update(target_span=span, required=required, extraction=target, outcome_clause=outcome, conditions=conditions,
                  focus_id=focus, candidate_ids=candidates)
    shown = [outcome, *conditions, *roles.values()]
    if not isinstance(required, list) or not all(isinstance(s, str) and s.strip() and any(s in part for part in shown)
                                                for s in required):
        return dict(result, reason="a required qualifier has no source span")
    required = [s for s in required if s not in {"它", "它们", "他", "她", "这个", "那个", "到底", "究竟"}]
    result["required"] = required
    quoted = _direct(span.strip().rstrip("。？！?") + "？")
    # Keep the original manner verb when the checked item explicitly goes into
    # the checked receptacle. A topic-fronted or reversed clause uses the template.
    candidates = [quoted]
    if fixed:
        item, container = roles["movable"], roles["receptacle"]
        movement = quoted.partition(item)[2].partition(container)[0]
        candidates = [quoted, fixed] if re.search("[进入]", movement) and container in quoted else [fixed]
        # Keep the full receptacle phrase together with its location when an
        # inverted spoken question names the moving item only as "它".
        fronted, label, rest = outcome.partition(container)
        if label and item not in fronted and not INTERROGATIVE.search(fronted) and rest.endswith("它"):
            action = rest[:-1]
            match = INSERT.search(action)
            if match and match.end() == len(action) and MODAL.fullmatch(_direct(action[:match.start()])):
                candidates.insert(0, _direct(item + action + fronted + label + "？"))
    if conditions:
        candidates=[_direct("".join([*(c for c in conditions if c not in q),q])) for q in candidates]
    for question in (*candidates, _direct(target.get("question"))):
        if _fits(question, required, roles):
            return dict(result, accepted=True, question=question, roles=roles)
    repair = await model.ask("qualified-rephrase", REPHRASE, {
        "unknown": span, "conditions": conditions, "required": required, **roles}, sample=sample)
    question = _direct(repair.get("question"))
    if _fits(question, required, roles):
        return dict(result, accepted=True, question=question, roles=roles, repair=repair)
    return dict(result, reason="question lost a required qualifier or participant", repair=repair)


async def shorten_qualified(model, *, original, cue, now, question, sample, prepared):
    if not prepared.get("accepted") or question != prepared["question"] or cue.get("role") != "user":
        raise ValueError("shortening requires the checked question and a visible user cue")
    attempts, feedback = [], {}
    for attempt in (1, 2):
        key = f"{sample}/{attempt}"
        facts = await model.ask("outcome-lead", FACTS, {"cue": cue["text"], **feedback}, sample=key)
        wording = normalize_forward_steps(facts, cue)
        frame = {"steps": wording.get("steps"), "target_span": prepared["target_span"], "question": question}
        text, issue, fact_review, question_review, checks = "", "", {}, {}, {}
        try:
            lead, text = _assemble(frame, original, cue, now)
        except ValueError as exc:
            issue = str(exc)
        else:
            steps = [dict(step, when=_complete_time(step["when"], cue["text"]), verb=_verb_for_reader(step))
                     for step in frame["steps"]]
            audit = {"original": original["text"], "lead": lead, "question": question,
                     "required": prepared["required"], "target_span": prepared["target_span"]}
            audit_prompt = QUESTION_CHECK
            if prepared["roles"]:
                # Speakers may front the receptacle or use a pronoun in the original.
                # Direction was resolved twice against the source before composition.
                # Check the actual question's meaning against those roles independently.
                audit = {"fit": prepared["roles"], "required": prepared["required"], "lead": lead,
                         "question": question}
                audit_prompt = """fit 是已经由两次来源核对确定的待解问题：movable 能否放入 receptacle。
核对实际问句的中文含义，不能只看名词顺序。物件与容器方向相同且 required 的所有限定实际修饰正确时 same_outcome=true。
若问反了、换成准备动作、漏了姿态或次数等限定，则为 false。直接问能否放入不预设已经试过；
no_assumption 检查是否额外断言试过或用户知道答案。direct 检查是否是短问句且未重述 lead 的过程。
返回 JSON，same_outcome、no_assumption、direct 各为布尔值，reason 简述。"""
            fact_review, question_review = await asyncio.gather(
                model.ask("outcome-lead-check", FACT_CHECK, {"cue": cue["text"], "steps": steps}, sample=key),
                model.ask("outcome-question-check", audit_prompt, audit, sample=key),
            )
            errors = _booleans(fact_review, [name + "_error" for name in FACT_FIELDS])
            checks = {name: not errors[name + "_error"] for name in FACT_FIELDS}
            flags = _booleans(question_review, QUESTION_FIELDS)
            checks.update(question=flags["same_outcome"] and flags["no_assumption"], natural=flags["direct"])
        accepted = not issue and all(checks.values())
        attempts.append({"text": text, "frame": frame, "checks": checks, "format_issue": issue,
                         "fact_review": fact_review, "question_review": question_review, "accepted": accepted})
        if accepted:
            return {"accepted": True, "reply": text, "attempts": attempts}
        if question_review and not checks["question"]:
            break
        feedback = {"previous": facts, "fix": issue or fact_review.get("reason") or question_review.get("reason")}
    return {"accepted": False, "reply": "", "attempts": attempts}
