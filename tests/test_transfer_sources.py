import asyncio
import json
import unittest
from unittest.mock import patch

from memory_framework import transfer_review


class TransferSourcesTests(unittest.IsolatedAsyncioTestCase):
    async def test_competing_failure_must_quote_both_parts_from_the_same_source(self):
        records=[{"id":"p","text":"试后改好了。","review_role":"usable"},
                 {"id":"off","text":"试过单独收尾。最后还是很紧张。","review_role":"counterexample"},
                 {"id":"n","text":"只按半速练。加速后又脱拍。","review_role":"counterexample"}]
        for quote in ("加速后又脱拍。","最后还是很紧张。"):
            async def choose(messages,parse,limit):
                self.assertEqual(set(json.loads(messages[1]["content"])["records"]),{"off","n"})
                return parse({"id":"n","action":"只按半速练。","observed":quote})
            with patch.object(transfer_review,"compare_transfer",return_value={"text":"核对"}) as check:
                facts=await transfer_review.review_transfer_sources(choose,"哪里会失效？","练习衔接",records,target="衔接")
            self.assertEqual([f["event_id"] for f in facts],["p","n"] if quote.startswith("加速") else ["p"])
            self.assertEqual(check.await_count,len(facts))

    async def test_routing_suggestions_are_checked_from_the_originals_not_voted_on_again(self):
        records = [{"id":"ok","text":"试了一角，修好再贴。","review_role":"usable"},
                   {"id":"bad","text":"只试了常温，冷藏后掉落。","review_role":"counterexample"}]
        async def no_new_vote(*args):
            self.fail("The pair is already nominated")

        checked = []
        async def compare(ask, question, left, right, role, target):
            checked.append((right, role, target))
            if role == "usable":
                return None  # The route can be wrong; an unsupported citation must not survive.
            return {"outcome":"failure","text":right}

        with patch.object(transfer_review, "compare_transfer", compare):
            facts = await transfer_review.review_transfer_sources(
                no_new_vote, "以前呢？", "先试一件再批量做。", records, target="发现批量风险")
        self.assertCountEqual(checked, [(r["text"], r["review_role"], "发现批量风险") for r in records])
        self.assertEqual([f["event_id"] for f in facts], ["bad"])

    async def test_a_partial_hint_survives_an_empty_independent_nomination(self):
        async def ask(messages, parse, limit):
            return parse({"selections":[]})
        records = [{"id":"a","text":"试过但掉落了。","review_role":"counterexample"}]
        with patch.object(transfer_review, "compare_transfer", return_value={"outcome":"failure"}) as check:
            facts = await transfer_review.review_transfer_sources(ask,"以前呢？","试样。",records,target="发现缺陷")
            check.assert_awaited_once()
            self.assertEqual(facts[0]["event_id"],"a")

    async def test_selection_never_supplies_its_own_claim_to_the_reviewer(self):
        anchor = "准备明天核对名单。具体怎么核对还没选。"
        source = "两个人各查一份。差一条就看原件。那次发现了错名。"
        intervals = {"anchor_range": {"first": 1, "last": 1}, "candidate_range": {"first": 1, "last": 2}}
        calls = []
        async def ask(messages, parse, limit):
            body = json.loads(messages[1]["content"])
            self.assertEqual(body["anchor_spans"][0]["text"], "准备明天核对名单。")
            return parse({"selections": [{"id":"a","role":"usable",**intervals}]})

        async def compare(ask, question, left, right, role):
            calls.append((left, right, role))
            return {"text":"两个人各查一份。","outcome_quote":"那次发现了错名。","outcome":"success"}

        with patch.object(transfer_review,"compare_transfer",compare):
            reviewed = await transfer_review.review_transfer_sources(ask,"有没有可以借鉴的？",anchor,
                                                                     [{"id":"a","text":source}])
        self.assertEqual(calls, [(anchor,source,"usable")])
        self.assertEqual(reviewed[0]["event_id"], "a")
        for field, invalid in (("id","another-room"),("role","uncertain"),("shared_action","保证没有错漏")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                transfer_review._read_passages({"selections":[{"id":"a","role":"usable",**intervals,field:invalid}]},
                                               anchor,[{"id":"a","text":source}],("usable",))

    async def test_one_unavailable_review_does_not_discard_independent_approved_source(self):
        ids = ("a", "b")
        prompts = []
        async def ask(messages, parse, limit):
            if messages[0]["content"]=="shared source":
                prompts.append("shared")
                await asyncio.sleep(0)
                return parse(1)
            selected = [{"id":key,"role":"usable","anchor_range":{"first":1,"last":1},
                         "candidate_range":{"first":1,"last":1}} for key in ids]
            return parse({"selections":selected})
        async def compare(ask, question, left, right, role):
            await ask([{"role":"system","content":"shared source"}],int,10)
            if right=="不可用":
                raise ValueError("invalid source quote")
            return {"text":right,"outcome_quote":"有用","outcome":"success"}
        with patch.object(transfer_review,"compare_transfer",compare):
            with self.assertLogs(transfer_review.__name__,level="WARNING"):
                reviewed=await transfer_review.review_transfer_sources(ask,"过去呢？","当前",
                    [{"id":"a","text":"有用"},{"id":"b","text":"不可用"}])
            self.assertEqual([f["event_id"] for f in reviewed],["a"])
            self.assertEqual(prompts,["shared"])
            with self.assertRaisesRegex(ValueError,"invalid source quote"):
                await transfer_review.review_transfer_sources(ask,"过去呢？","当前",
                    [{"id":"a","text":"不可用"},{"id":"b","text":"不可用"}])

    def test_a_long_record_exposes_only_a_checked_contiguous_window(self):
        prefix = "间接提到另一件事"*90 + "。"
        source = prefix + "对照了两份记录。得到结果。"
        row = {"id":"a","role":"usable","anchor_range":{"first":1,"last":1},"candidate_range":{"first":2,"last":3}}
        self.assertEqual(transfer_review._read_passages({"selections":[row]},"要核对。",[{"id":"a","text":source}],
            ("usable",)),[("a","usable","要核对。","对照了两份记录。得到结果。")])
