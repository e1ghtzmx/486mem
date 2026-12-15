"""Optional, send-free follow-up on unresolved outcomes. A host supplies opportunities and model judgments."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json


OPEN = {"unfinished", "awaiting_follow_up"}
STATES = OPEN | {"closed", "do_not_revisit"}


def _at(stamp):
    result = datetime.fromisoformat(stamp)
    if result.utcoffset() is None:
        raise ValueError("A time zone is required")
    return result


def stored_progress(value, previous, event):
    """Called inside the native store's version transaction for the opt-in extension."""
    if "owner" not in value and "owner_quote" in value:
        raise ValueError("Ownership evidence must accompany an ownership proposal")
    if "owner" not in value and not (previous or {}).get("pending_source"):
        return value
    previous = previous or {}
    owner = value.get("owner", "unknown")
    if previous and "pending_source" not in previous and owner=="unknown":
        # An older summary has no source-attributed ownership history.
        return {k:v for k,v in value.items() if k not in {"owner","owner_quote"}}
    if owner not in {"user", "either", "unknown"}:
        raise ValueError("Choose user, either, or unknown for follow-up ownership")
    quote = value.get("owner_quote", "")
    if not isinstance(quote, str) or quote not in event["text"] or (owner=="unknown" and quote):
        raise ValueError("Ownership evidence must come from the current user event")
    old_owner = previous.get("owner", "unknown")
    only=value.get("ownership_only",False)
    if type(only) is not bool or only and owner=="unknown":
        raise ValueError("An ownership-only revision must include the actual ownership change")
    saved = {k:v for k,v in value.items() if k not in {"owner", "owner_quote","ownership_only"}}
    if owner == "unknown" or owner == old_owner and not quote:
        owner = old_owner
        owner_id = previous.get("owner_source")
    else:
        if not quote.strip():
            raise ValueError("Changing who may initiate requires their original words")
        owner_id = event["event_id"]
    saved.update(owner=owner, pending_source=event["event_id"])
    if owner_id:
        saved["owner_source"]=owner_id
        if only or owner_id==previous.get("owner_only_source"):
            saved["owner_only_source"]=owner_id
    return saved


@dataclass(frozen=True)
class _Grant:
    scope: str
    event: str
    anchor: str
    revision: int
    memory: str
    cue: str

    def allows(self, scope, event, row, ids):
        return (scope.key == self.scope and event["event_id"] == self.event
                and event["kind"] == "opportunity" and not event["text"].strip()
                and row["anchor_id"] == self.anchor and row["memory_id"] == self.memory
                and row["head_version"] == self.revision and row["state"] in OPEN
                and row.get("owner") != "user" and row.get("review_at") is None
                and list(ids) == [self.anchor, self.cue] and self.anchor != self.cue)


def pending_granted(grant, scope, event, row, ids):
    return type(grant) is _Grant and grant.allows(scope, event, row, ids)


@dataclass(frozen=True)
class PreparedFollowup:
    """Opaque, process-local draft. Validate it at the final delivery boundary."""
    grant: _Grant
    decision_json: str


class PendingFollowup:
    """Provide consider() an existing authorized event. The result is a decision, never a send."""
    def __init__(self, bridge, adviser):
        self.bridge = bridge
        self.store = bridge.store
        self.adviser = adviser
        self.two_clocks = callable(getattr(self.store, "knowledge_time", None))

    def _progress(self, scope, at, known, *, initiative, pending_only=False):
        if self.two_clocks:
            return self.store.conversation_progress(scope, as_of=at, known_at=known, for_initiative=initiative,
                                                    pending_only=pending_only)
        return self.store.conversation_progress(scope, known_at=min(_at(at),_at(known)).isoformat(),
                                                pending_only=pending_only)

    def _read(self, scope, ids, at, known, *, initiative):
        ids = list(dict.fromkeys(ids))
        rows = []
        for i in range(0, len(ids), 16):
            rows.extend(self.store.read_evidence(scope,ids[i:i+16],as_of=at,known_at=known,for_initiative=initiative))
        return {r["event_id"]:r for r in rows}

    def _now(self):
        return self.store.knowledge_time() if self.two_clocks else datetime.now(timezone.utc).isoformat()

    async def observe(self, scope, event_id):
        """Called after ingesting a user event. A proposal is still subject to native version checks."""
        e = self.store.get_event(scope,event_id)
        if not e or e["kind"] != "user_message":
            raise ValueError("A stored user message in this scope is required")
        at,known = e["occurred_at"],e.get("ingested_at", e["occurred_at"])
        rows = self._progress(scope,at,known,initiative=False)
        if len(rows)>12:
            # Surface relevant closed items as well as recent open items for revisions.
            matches=self.store.recall(scope,e["text"][:240],intent="current",limit=12,as_of=at,known_at=known)
            relevant={m["memory_id"] for m in matches if m["kind"]=="progress"}
            rows=sorted(rows,key=lambda p:(p["memory_id"] not in relevant,p["state"] not in OPEN))[:12]
        anchors = self._read(scope,[s for r in rows for s in (r["anchor_id"],r.get("pending_source")) if s],
                             at,known,initiative=False)
        prior = {r["anchor_id"]:r for r in rows if r["anchor_id"] in anchors}
        updates = await self.adviser.updates(e, [(r,anchors[a]) for a,r in prior.items()])
        seen, saved = set(), []
        for u in updates:
            a = u["anchor"]
            if (a in seen or a != event_id and a not in prior or u["state"] not in STATES
                    or not isinstance(u["detail"],str) or not u["detail"].strip()):
                raise ValueError("Invalid or duplicate progress proposal")
            seen.add(a)
            affirmed=False
            if a in prior and prior[a]["state"] in {"closed","do_not_revisit"} and u["state"] in OPEN:
                reopen=u.get("reopen_quote","")
                old=anchors.get(prior[a].get("pending_source"))
                if (old is None or not isinstance(reopen,str) or not reopen.strip() or reopen not in e["text"]
                        or prior[a]["state"]=="do_not_revisit"
                        or not await self.adviser.reopens(old,e,reopen)):
                    continue
                affirmed=True
            if a in prior and prior[a].get("owner") == "user" and u["owner"] == "either" and not u.get("owner_quote"):
                continue
            value={"state":u["state"],"next_step":u["detail"],"owner":u["owner"],
                   "owner_quote":u.get("owner_quote","")}
            if u.get("ownership_only") is True:
                value["ownership_only"]=True
            digest=sha256(json.dumps([event_id,a],ensure_ascii=False).encode()).hexdigest()
            proposal={"proposal_id":"pending-"+digest,"value":value,"evidence_ids":list(dict.fromkeys([a,event_id]))}
            if a in prior:
                proposal.update(operation="revise",relation="supersession",memory_id=prior[a]["memory_id"],
                                base_version=prior[a]["head_version"])
            else:
                proposal.update(operation="add",kind="progress",subject=a,predicate="conversation_progress")
            saved.append(self.store.propose(scope,proposal,event_id=event_id,approved=affirmed))
        return saved

    def candidates(self, scope, recent, at, known, limit=4):
        """Only admitted, visible, askable items compete; do not copy transcripts into a second index."""
        if not 0<=limit<=4:
            raise ValueError("Use up to four opening candidates")
        recent_order={s["event_id"]:i for i,s in enumerate(recent)}
        referenced={s["metadata"]["topic_anchor_id"]:i for i,s in enumerate(recent)
                    if s.get("metadata",{}).get("topic_anchor_id")}
        rows=self._progress(scope,at,known,initiative=True,pending_only=True)
        def last_link(p):
            update=p["pending_source"]
            return max(referenced.get(p["anchor_id"],-1),
                       recent_order.get(update,-1) if update not in (p["anchor_id"],p.get("owner_only_source")) else -1)
        rows.sort(key=last_link,reverse=True)
        result=[]
        for i in range(0,len(rows),8):
            if len(result)>=limit:
                break
            chunk=rows[i:i+8]
            visible=self._read(scope,[s for p in chunk for s in self._proof(p)],at,known,initiative=True)
            for p in chunk:
                if all(s in visible and visible[s]["metadata"].get("evidence_role")!="policy" for s in self._proof(p)):
                    result.append((p,visible[p["anchor_id"]],visible[p["pending_source"]]))
                    if len(result)==limit:
                        break
        return result

    @staticmethod
    def _proof(p):
        return [s for s in (p["anchor_id"],p["pending_source"],p.get("owner_source")) if s]

    async def consider(self, scope, event_id, *, now=None, known_at=None):
        return await self._consider(scope,event_id,now=now,known_at=known_at,prepare=False)

    async def prepare(self, scope, event_id, *, now=None, known_at=None):
        result=await self._consider(scope,event_id,now=now,known_at=known_at,prepare=True)
        return result if isinstance(result,PreparedFollowup) else None

    def validate_delivery(self, scope, draft, *, permitted, now=None):
        """Take a fresh knowledge snapshot; callers sample their current delivery policy at this boundary."""
        skip={"action":"skip"}
        if permitted is not True or not isinstance(draft,PreparedFollowup) or draft.grant.scope!=scope.key:
            return skip
        grant=draft.grant
        decision=json.loads(draft.decision_json)
        known=self._now()
        at=now or known
        event=self.store.get_event(scope,grant.event,**({"known_at":known} if self.two_clocks else {}))
        if (not event or event["metadata"].get("allowed") is not True
                or not _at(event["occurred_at"])<=_at(at)<_at(event["metadata"]["expires_at"])):
            return skip
        # A fresh user turn supersedes a no-message opening, including while its semantic write is in flight.
        later=self.store.recall(scope,intent="evidence",since=event["occurred_at"],as_of=at,known_at=known,
                                limit=1,exclude_kinds=("opportunity","assistant_message","feedback","tool_result"))
        if later and later[0]["kind"]=="user_message":
            return skip
        rows=self._progress(scope,at,known,initiative=True,pending_only=True)
        row=next((r for r in rows if r["anchor_id"]==grant.anchor),None)
        ids=decision["evidence_ids"]
        if not row or not grant.allows(scope,event,row,ids):
            return skip
        required=set(self._proof(row)) | set(ids)
        visible=self._read(scope,required,at,known,initiative=True)
        if required!=visible.keys():
            return skip
        return self.bridge.validate_decision(scope,grant.event,decision,now=at,pending_grant=grant,
                                              **({"known_at":known} if self.two_clocks else {}))

    async def _consider(self, scope, event_id, *, now, known_at, prepare):
        event=self.store.get_event(scope,event_id,**({"known_at":known_at} if self.two_clocks else {}))
        if not event or event["kind"]!="opportunity" or event["text"].strip():
            raise ValueError("Use an existing blank opportunity in this scope")
        at=event["occurred_at"]
        now_override=now
        now=now or self._now()
        known=known_at or event.get("ingested_at",at)
        skip={"action":"skip"}
        meta=event["metadata"]
        if (meta.get("allowed") is not True or _at(known)<_at(event.get("ingested_at",at))
                or not _at(at)<=_at(now)<_at(meta["expires_at"])):
            return skip
        kwargs={"known_at":known} if self.two_clocks else {}
        ctx=self.bridge.open_turn(scope,event_id,**kwargs)
        recent_ids=[r["event_id"] for r in ctx["recent_events"] if r["kind"]=="user_message"]
        # Candidate filtering alone cannot prevent a blocked topic from being
        # proposed as another topic's supporting message. Use the full snapshot,
        # not the shortened list of progress entries shown to the model.
        blocked={source for row in self._progress(scope,at,known,initiative=False)
                 if row["state"] not in OPEN or row.get("owner")=="user"
                 for source in self._proof(row)}
        visible=self._read(scope,[s for s in recent_ids if s not in blocked],at,known,initiative=True)
        recent=[visible[s] for s in recent_ids if s in visible and visible[s]["metadata"].get("evidence_role")!="policy"
                and visible[s]["metadata"].get("topic_anchor_id") not in blocked]
        if not recent:
            return skip
        candidates=self.candidates(scope,recent,at,known)
        if not candidates:
            return skip
        by_id={r["anchor_id"]:(r,original,latest) for r,original,latest in candidates}
        pairs=[(a,s["event_id"]) for a,(p,orig,latest) in by_id.items() for s in recent
               if s["event_id"] not in {a,p.get("owner_only_source")} and s["metadata"].get("topic_anchor_id") in (None,a)
               and _at(s["occurred_at"])>_at(orig["occurred_at"]) and _at(s["occurred_at"])>=_at(latest["occurred_at"])]
        if not pairs:
            return skip
        # A host link is as relevant as a previously stored semantic update.
        # A single older update may not bypass competition with a new link.
        topics={r["event_id"]:r["metadata"].get("topic_anchor_id") for r in recent}
        linked=[(a,c) for a,c in pairs if c==by_id[a][0]["pending_source"] or topics[c]==a]
        # A newer unlinked turn can make a different result checkable even
        # when its write was inconclusive. Never fast-track the stale link.
        if len(pairs)==1 or len(linked)==1 and linked[0][1]==recent[-1]["event_id"]:
            pair=linked[0] if linked else pairs[0]
        else:
            shown={c for _,c in pairs}
            possible={a for a,_ in pairs}
            pair=await self.adviser.choose([row for row in candidates if row[0]["anchor_id"] in possible],
                                           [r for r in recent if r["event_id"] in shown])
        if not pair:
            return skip
        anchor,cue_id=pair
        if (anchor,cue_id) not in pairs:
            return skip
        cue=next(s for s in recent if s["event_id"]==cue_id)
        p,original,latest=by_id[anchor]
        p=dict(p)
        if p.get("owner_source"):
            ownership=self._read(scope,[p["owner_source"]],at,known,initiative=True).get(p["owner_source"])
            if not ownership:
                return skip
            p["owner_original"]=ownership["text"]
        judged=await self.adviser.review(p,original,latest,cue,now)
        if not judged:
            return skip
        grant=_Grant(scope.key,event_id,anchor,p["head_version"],p["memory_id"],cue_id)
        ids=[anchor,cue_id]
        final_known=known_at or self._now()
        final_at=now_override or self._now()
        status=next((r for r in self._progress(scope,final_at,final_known,initiative=True) if r["anchor_id"]==anchor),None)
        if not status or not grant.allows(scope,event,status,ids):
            return skip
        proof=list(dict.fromkeys([*self._proof(p),cue_id]))
        if len(self._read(scope,proof,final_at,final_known,initiative=True))!=len(proof):
            return skip
        if _at(final_at)>=_at(meta["expires_at"]):
            return skip
        decision={"action":"speak","topic":p["next_step"],"reason":judged["reason"],"reply":judged["reply"],
                  "evidence_ids":ids,"experience_quote":original["text"][:120]}
        shown={**ctx,"experience_hints":[{"event_id":anchor,"text":original["text"]}],
               "recent_events":[{"event_id":cue_id,"text":cue["text"]}]}
        decision=self.bridge.validate_decision(scope,event_id,decision,now=final_at,context=shown,pending_grant=grant,
                                              **({"known_at":known_at} if self.two_clocks else {}))
        return PreparedFollowup(grant,json.dumps(decision,ensure_ascii=False)) if prepare else decision
