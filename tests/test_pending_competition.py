"""Arrange several eligible threads and a newer host-linked user message. No model or sender."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from memory_framework import MemoryBridge, MemoryStore, Scope
from memory_framework.pending import PendingFollowup
from memory_framework.pending_model import PendingModel


class LinkAwareAdviser:
    """Only select a visible explicit reference. Never infer an outcome from the user message."""
    def __init__(self):
        self.inspected=[]

    async def updates(self,event,previous):
        return [event["metadata"]["proposal"]]

    async def choose(self,candidates,recent):
        self.inspected.append([p["anchor_id"] for p,_,_ in candidates])
        for r in reversed(recent):
            a=r["metadata"].get("topic_anchor_id")
            if a in self.inspected[-1]:
                return a,r["event_id"]
        return None

    async def review(self,row,original,latest,cue,now):
        if cue["metadata"].get("topic_anchor_id")!=row["anchor_id"]:
            return None
        return {"reply":"新图已经到了。第一行的字看得清吗？","reason":"新图让原来的问题可以核实了。"}


class PendingCompetition(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp=self.enterContext(TemporaryDirectory())
        self.moment=datetime(2025,1,1,tzinfo=timezone.utc)
        options={"clock":lambda:self.moment} if hasattr(MemoryStore,"knowledge_time") else {}
        self.store=MemoryStore(Path(temp)/"fixture.db",**options)
        self.scope=Scope("test","bot","subject","room")
        self.adviser=LinkAwareAdviser()
        self.flow=PendingFollowup(MemoryBridge(self.store),self.adviser)

    def add(self,key,text,kind="user_message",**metadata):
        self.moment+=timedelta(minutes=1)
        return self.store.record_event(self.scope,event_id=key,kind=kind,text=text,
                                       occurred_at=self.moment.isoformat(),metadata=metadata)

    async def thread(self,key,*,state="unfinished",holder=False,anchor=None):
        text="旧图的第一行还有一个字看不清。" if not holder else "这个结果我自己来报。"
        self.add(key,text,proposal={"anchor":anchor or key,"state":state,"detail":"第一行的文字",
                    "owner":"user" if holder else "unknown","owner_quote":text if holder else ""})
        saved=await self.flow.observe(self.scope,key)
        self.assertEqual(saved[0]["status"],"applied")

    async def open(self):
        self.add("chance","","opportunity",allowed=True,expires_at=(self.moment+timedelta(minutes=8)).isoformat())
        return await self.flow.consider(self.scope,"chance",now=self.moment.isoformat())

    async def test_explicit_link_survives_four_newer_similar_topics(self):
        await self.thread("original")
        for i in range(5):
            await self.thread(f"other{i}")
        self.add("image","工作室把高清图发来了。",topic_anchor_id="original")
        decision=await self.open()
        self.assertEqual(decision.get("evidence_ids"),["original","image"])
        self.assertTrue(all(len(group)<=4 for group in self.adviser.inspected))

    async def test_old_progress_link_does_not_hide_a_new_reference_to_another_thread(self):
        await self.thread("original")
        await self.thread("second")
        await self.thread("second-update",anchor="second")
        self.add("image","工作室发了原稿高清图。",topic_anchor_id="original")
        decision=await self.open()
        self.assertEqual(decision.get("evidence_ids"),["original","image"])

    async def test_new_unlinked_turn_still_competes_with_earlier_update(self):
        await self.thread("original")
        await self.thread("second")
        await self.thread("second-update",anchor="second")
        self.add("unlinked","刚收到工作室发来的原稿高清图。")
        self.assertEqual(await self.open(),{"action":"skip"})
        self.assertEqual(set(self.adviser.inspected[-1]),{"original","second"})

    async def test_link_does_not_override_user_first_closure_or_refusal(self):
        await self.thread("other")
        await self.thread("held",holder=True)
        await self.thread("closed",state="closed")
        await self.thread("declined",state="do_not_revisit")
        for key in ("held","closed","declined"):
            self.add("cue-"+key,"工作室发来更新了。",topic_anchor_id=key)
        self.assertEqual(await self.open(),{"action":"skip"})
        for group in self.adviser.inspected:
            self.assertTrue(set(group).isdisjoint({"held","closed","declined"}))


class PendingWriteAliases(unittest.IsolatedAsyncioTestCase):
    async def test_reordered_references_bind_to_their_own_original(self):
        event={"event_id":"received","text":"西馆的玻璃底片高清扫描件发来了。","occurred_at":"2026-01-01T12:00:00Z"}
        old=[({"anchor_id":key,"state":"unfinished"},{"text":text}) for key,text in
             [("other","东馆的照片还没到。"),("target","西馆的玻璃底片高清扫描件，年份看得清吗？")]]
        async def ask(stage,prompt,data):
            if stage=="pending.write":
                self.assertEqual(data["previous"][0]["original"],old[1][1]["text"])
                return {"updates":[{"anchor":data["previous"][0]["anchor"],"owner":"unknown",
                                    "state":"unfinished","detail":"年份看得清吗？"}]}
            self.assertEqual(stage,"pending.write_check")
            self.assertEqual(data["old"],old[1][1]["text"])
            return {"supports":True,"quote":"西馆的玻璃底片高清扫描件发来了。"}
        row,=await PendingModel(ask).updates(event,old)
        self.assertEqual(row["anchor"],"target")

    async def test_unoffered_write_id_cannot_refer_to_another_event(self):
        async def ask(*args):
            return {"updates":[{"anchor":"p1"}]}
        with self.assertRaisesRegex(ValueError,"Unknown pending anchor"):
            await PendingModel(ask).updates({"event_id":"e","text":"结果未定。","occurred_at":"now"},[])
