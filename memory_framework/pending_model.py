"""Provider-neutral semantic decisions for pending follow-ups. The host supplies ask(stage, prompt, data)."""
from datetime import datetime
from .hybrid_rank import lexical_rank


WRITE = (
    "逐条读用户原话，判断是否新增或更新一件结果仍不清楚的事。previous 是本范围内可供修订的事项，event 是本条原话。"
    "无关闲聊返回空 updates。不要因同名、近似场所或容易混淆的词，把另一对象的消息写进已有事项。"
    "先单独读 event。用户明确有待验证的问题、正在等试验条件时要新建，不能因 previous 中没有相同主题而漏记。"
    "再核对 previous。如果新消息使已有事项的先决条件发生变化，即使没重复提问也要更新原事项，保留未知结果。"
    "材料到手不表示已经查看或有了结论。无对应事项的单纯到货通知不要新建。不要改写参与者和信息的方向。"
    "返回 JSON {updates:[{anchor,state,owner,detail,owner_quote,reopen_quote}]}。新事项 anchor 填 event.id，"
    "已有事项必须填 previous.anchor。state 只用 unfinished,awaiting_follow_up,closed,do_not_revisit。"
    "owner 只在当前原话明确保留用户先报权时填 user，明确表示助手也可主动问才填 either，"
    "其余填 unknown 以沿用以前约定。owner_quote 逐字摘这个明确意思。reopen_quote 只摘明确推翻此前结案的原话。"
    "detail 直写到底是谁、哪个对象、在何限定下的哪件结果未知；最多100字。"
)
CHOOSE = (
    "现在没有用户消息，也没有提醒。只在某件可问的旧事和一条较新的原话之间确有联系、"
    "该消息使同一对象的结果变得更可查明时，提名一对。地点或对象不同，或者仍须等将来发生的消息，均跳过。"
    "只输出 JSON {anchor, cue}，填所给的来源编号；无合适组合两项填 null。"
)
UPDATE_CHECK = (
    "独立核对这项写入是否真有原话依据。两段原话是否确指同一对象的同一个未知结果，摘要有无补造动作人物或颠倒方向？"
    "若提案为 closed，须真的知道结果；若为 user/either，须本句明确改变谁先开口。已结案后重新打开须明确推翻旧答案。"
    "有关联但未弄清结果的新资料可以是进展。返回 JSON {supports:布尔, quote:'本次原话的逐字连续证据'}。"
)
REOPEN = (
    "只判定后一条原话是否明确推翻前一条已经给出的同一结果、承认旧答案错了，或明确要求重开这件事。"
    "检验时两段必须都读。新的通知、另一个人的不知情、材料没写结果、条件刚满足，均不能撤回先前已经得到的答案。"
    "只有确实撤回才填 retracts，否则填 stands。返回 JSON {status, previous_answer, withdrawal}，"
    "后两项分别逐字摘旧结论和新原话中明确撤回的句段；stands 时 withdrawal 留空。"
)
OWNER = (
    "只核对本次原话与旧事项是否同一对象，当前用户是否明确保留或交还主动发问权。忽略待写摘要。"
    "用户说要自己先报或叫助手别主动问填 user；明确允许助手先问填 either；没有新约定填 unknown。"
    "可以带条件，条件不必已经满足。quote 从本次原话连续逐字摘出完整约定及其时间、前提。"
    "返回 JSON {owner,quote}，unknown 时 quote 留空。"
)
WHEN = (
    "permission 是用户最后授予发问权的原话，cue 是最近的新事实。只有用户明示的先决条件现在已有依据满足"
    "（或没有条件）才可以开口。存在一个其他新线索不能代替该前提，未来才会发生也不够。"
    "返回 JSON {allowed:布尔,basis:'cue里面显示该条件已兑现的连续原话；没有条件时留空',"
    "conditional:布尔}。"
)
AUDIT = (
    "独立核对原话、时钟和最终问候。原事项及最新状态指的是同一对象，线索真实来自一条之后的用户陈述，"
    "使原问题而非别的事项更能获知；不能只凭日期或词相像。用户说要自己报则不可问，解决的事也不可问。"
    "核对前句含谁何时看到或转发的准确事实，第一人称属于用户，绝不冒充亲历。"
    "末句只能问还不知道的最终结果，答案对象、方向与限定不能移位或省略，不得假定已经试过。"
    "返回 JSON {same_target:布尔,new_access:布尔,may_ask:布尔,faithful_question:布尔,faithful_lead:布尔}。"
)


def statement(event):
    return {"id":event["event_id"],"text":event["text"],"at":event["occurred_at"]}


class PendingModel:
    def __init__(self, ask, *, language="zh", civil_timezone=None):
        if language not in {"zh","ja"}:
            raise ValueError("Unsupported pending reply language")
        self._ask=ask
        self.language=language
        self.civil_timezone=civil_timezone

    async def ask(self,stage,prompt,payload,*,sample=""):
        return await self._ask(stage,prompt,payload)

    async def updates(self,event,previous):
        # Keep long host identifiers out of the proposal. Aliases only live in this call.
        if len(previous)>1:
            hits=lexical_rank(event["text"],[{"id":p["anchor_id"],"text":o["text"]} for p,o in previous],
                              limit=len(previous))
            rank={r["id"]:i for i,r in enumerate(hits)}
            previous=sorted(previous,key=lambda item:rank.get(item[0]["anchor_id"],len(rank)))
        aliases={"new":event["event_id"]}
        known=[]
        for i,(p,original) in enumerate(previous,1):
            key=f"p{i}"
            aliases[key]=p["anchor_id"]
            known.append({"anchor":key,"state":p["state"],"detail":p.get("next_step",""),
                          "owner":p.get("owner","unknown"),"original":original["text"]})
        value=await self.ask("pending.write",WRITE,{"event":dict(statement(event),id="new"),"previous":known})
        if not isinstance(value,dict) or not isinstance(value.get("updates"),list):
            raise ValueError("Invalid pending update envelope")
        originals={p["anchor_id"]:o for p,o in previous}
        states={p["anchor_id"]:p for p,_ in previous}
        admitted=[]
        for row in value["updates"]:
            if not isinstance(row,dict) or not isinstance(row.get("anchor"),str) or row["anchor"] not in aliases:
                raise ValueError("Unknown pending anchor")
            a=aliases[row["anchor"]]
            proposal=row
            row={**row,"anchor":a}
            if a in originals or row["owner"]!="unknown":
                verified=await self.ask("pending.write_check",UPDATE_CHECK,
                    {"old":originals[a]["text"] if a in originals else event["text"],
                     "event":event["text"],"proposal":proposal})
                quote=verified.get("quote")
                if (verified.get("supports") is not True or not isinstance(quote,str)
                        or not quote.strip() or quote not in event["text"]):
                    if self.language=="ja" and a in originals and row["state"]=="do_not_revisit":
                        withdrawn=await self.ask("pending.withdrawal",
                            "Independently compare original and event in the user's language. Is the user explicitly "
                            "asking not to discuss the same topic again? A changed answer or deferral alone is insufficient. "
                            "Return JSON with same_topic and declines as booleans, and evidence as an exact continuous "
                            "quote from event that expresses the user's refusal.",{"original":originals[a]["text"],"event":event["text"]})
                        evidence=withdrawn.get("evidence")
                        if (withdrawn.get("same_topic") is True and withdrawn.get("declines") is True
                                and isinstance(evidence,str) and evidence.strip() and evidence in event["text"]):
                            admitted.append({**row,"detail":states[a]["next_step"],"owner":"unknown","owner_quote":""})
                        continue
                    if a not in originals or row["owner"] not in {"user","either"}:
                        continue
                    # A false detail cannot cancel an independently evidenced change of initiative.
                    owner=await self.ask("pending.ownership",OWNER,{"original":originals[a]["text"],"event":event["text"]})
                    span=owner.get("quote")
                    if (owner.get("owner")!=row["owner"] or not isinstance(span,str)
                            or not span.strip() or span not in event["text"]):
                        continue
                    row={**row,"state":states[a]["state"],"detail":states[a]["next_step"],
                         "owner_quote":span,"ownership_only":True,"reopen_quote":""}
            admitted.append(row)
        return admitted

    async def reopens(self,previous,event,proposed_quote):
        obj=await self.ask("pending.reopen",REOPEN,{"prior":statement(previous),"new":statement(event)})
        old,new=obj.get("previous_answer"),obj.get("withdrawal")
        return (obj.get("status")=="retracts" and isinstance(old,str) and old.strip() and old in previous["text"]
                and isinstance(new,str) and new.strip() and new in event["text"])

    async def choose(self,candidates,recent):
        items=[{"anchor":p["anchor_id"],"original":original["text"],"latest":latest["text"]}
               for p,original,latest in candidates]
        messages=[statement(r) for r in recent]
        for data,event in zip(messages,recent,strict=True):
            if topic:=event.get("metadata",{}).get("topic_anchor_id"):
                data["topic_anchor_id"]=topic
        value=await self.ask("pending.choose",CHOOSE,{"items":items,"recent":messages})
        return (value["anchor"],value["cue"]) if value.get("anchor") and value.get("cue") else None

    async def review(self,p,original,latest,cue,now):
        if p["owner"]=="either":
            decision=await self.ask("pending.permission_now",WHEN,{"permission":p["owner_original"],"cue":cue["text"]})
            basis=decision.get("basis")
            if (decision.get("allowed") is not True or type(decision.get("conditional")) is not bool
                    or (decision["conditional"] and (not isinstance(basis,str) or not basis.strip() or basis not in cue["text"]))):
                return None
        if self.language=="ja":
            from .pending_language_ja import review
            return await review(self,p,original,latest,cue,now)
        from .pending_language_zh import prepare_question,verify_identity,shorten_qualified,_time_for_reader,_complete_time
        def local(event):
            data=statement(event)
            data["at"]=datetime.fromisoformat(data["at"]).astimezone(datetime.fromisoformat(now).tzinfo).isoformat()
            return dict(data,role="user")
        original,cue=local(original),local(cue)
        prepared=await prepare_question(self,original=original,cue=cue,sample="")
        if not prepared["accepted"]:
            return None
        question=prepared["question"]
        identity=await verify_identity(self,original=original,cue=cue,question=question,sample="")
        if not identity["accepted"]:
            return None
        text=await shorten_qualified(self,original=original,cue=cue,now=now,question=question,
                                     sample="",prepared=prepared)
        if not text["accepted"]:
            return None
        frame=next(x["frame"] for x in text["attempts"] if x["accepted"])
        clock_map=[{"source":s["when"],"in_reply":_time_for_reader(_complete_time(s["when"],cue["text"]),
                  datetime.fromisoformat(cue["at"]),datetime.fromisoformat(now))} for s in frame["steps"] if s["when"]]
        evidence={"original":original,"latest":local(latest),"cue":cue,"now":now,"calendar":clock_map,
                  "detail":p["next_step"],"owner":p["owner"],"reply":text["reply"]}
        if p.get("owner_original"):
            evidence["latest_ownership_statement"]=p["owner_original"]
        checked=await self.ask("pending.audit",AUDIT+" calendar 是按同一时区用程序完成的两次发言日期换算，"
            "source 和 in_reply 表示同一时刻；不要因相对词不同误判。核对其是否仍修饰相应人物和动作。",evidence)
        keys={"same_target","new_access","may_ask","faithful_question","faithful_lead"}
        if not isinstance(checked,dict) or checked.keys()!=keys or any(type(v) is not bool for v in checked.values()):
            raise ValueError("The pending audit must answer all five questions")
        if all(checked.values()):
            return {"reply":text["reply"],"reason":"A newer independent source makes the unresolved result checkable."}
        return None
