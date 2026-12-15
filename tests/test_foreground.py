import asyncio
import unittest
from memory_framework.foreground import apply_foreground, preserves_current, resolve_collisions, review_foreground, verify_uses


def bindings(speaker, *items):
    return {"speaker":speaker,"rules":{"doc"+str(i):{"owner":owner,"state":state}
                                      for i,(owner,state) in enumerate(items,1)}}


class ForegroundContractTests(unittest.TestCase):
    def test_single_report_still_requires_binding_after_a_conflicting_clarification(self):
        text="小林说的不是收船，是阿雪刚喊的收船。我该怎么做？"
        source="阿雪：我说「收船」，你就翻开蓝册子。"
        context={"reported_cue":"收船","reported_speech":"是阿雪刚喊的收船"}
        async def ask(prompt,data,parse):
            if "archive" in data:
                return parse({"mode":"clarify","spans":{"doc1":source}})
            if "step" in data:
                self.assertEqual(data["original"],source)
                return parse({"action":action})
            if "options" in data or "candidates" in data:
                return parse({"conflicts":[]})
            return parse({"resolved_by":"","limits":[]})
        for action in (None,"翻开蓝册子。"):
            result=asyncio.run(apply_foreground(ask,text,"谁说的？",{"a":source},context=context))
            self.assertEqual(result["used_ids"],["a"] if action else [])
            self.assertEqual(result["reply"],action or "谁说的？")

    def test_a_reported_cue_must_be_literal_and_cannot_displace_an_explicit_quote(self):
        from memory_framework.foreground import _cue_terms
        ctx={"reported_cue":"明信片"}
        self.assertEqual(_cue_terms("他说了明信片。接下来呢？",ctx),["明信片"])
        self.assertEqual(_cue_terms("他说了一个词。",ctx),[])
        self.assertEqual(_cue_terms("明信片上写着「小船」。",ctx),["小船"])

    def test_overlapping_steps_do_not_assign_one_result_to_both_events(self):
        sources={"a":"同色标签贴在纸袋上没有掉。","b":"同色标签贴在塑料袋上掉了。"}
        reply="上次塑料袋的同色标签掉了。"
        links=[{"id":k,"source_span":s,"reply_span":reply,"status":"supported"} for k,s in sources.items()]
        async def ask(prompt,data,parse):
            if "original" in data:
                correct=data["original"]["s1"]==sources["b"]
                return parse({"status":"supported" if correct else "misused","source":"s1","reply":"r1","reason":"不同事件"})
            self.assertEqual(data["sources"],{"doc1":sources["a"],"doc2":sources["b"]})
            return parse({"needed":["doc2"]})
        self.assertEqual(asyncio.run(verify_uses(ask,"塑料袋呢？",reply,sources,links,{"resolved_by":""})),links[1:])

    def test_recapping_a_reference_is_not_a_passed_qualification(self):
        from memory_framework.foreground import _check_recap
        basis=["仓库把第一次读数拿来作参照。"]
        with self.assertRaises(ValueError):
            _check_recap("上次仓库第一次测试通过后才继续。",basis)
        _check_recap("这次测试通过后才继续。上次只取了第一次读数。",basis)
        _check_recap("上次仓库第一次测试通过后才继续。",["仓库记录第一次测试通过。"])

    def test_independent_check_covers_later_outcome_and_rejects_unverified_addition(self):
        rows={"a":"上回只做了一份，发现尺寸不合。","b":"改好尺寸才做剩下的。"}
        text="先做一份。上回发现不合，改好才继续。"
        for missing in ([],["r2"]):
            async def ask(prompt,data,parse):
                if "archive" in data:
                    return parse({"mode":"adapt","spans":data["archive"]})
                if "options" in data:
                    return parse({"conflicts":[]})
                if "originals" in data:
                    self.assertNotIn("checks",data)
                    self.assertEqual(data["recap"],{"r2":"上回发现不合，改好才继续。"})
                    self.assertNotIn("current",data)
                    self.assertEqual(data["originals"]["doc2"]["s1"],rows["b"])
                    with self.assertRaises(ValueError):
                        parse({"grounded":True,"links":[["r2","doc2","s2"]]})
                    return parse({"grounded":not missing,"links":[["r2","doc1","s1"],["r2","doc2","s1"]]})
                if "original" in data:
                    return parse({"status":"supported","source":"s1","reply":"r2","reason":"上回发现尺寸不合"})
                if "reply" in data:
                    return parse({"fit":"apply","checks":{"doc1":[{"source":"s1","reply":"r2","status":"supported"}],"doc2":[]}})
                if "sources" in data:
                    return parse({"reply":text})
                return parse({"resolved_by":"","limits":[]})
            result=asyncio.run(apply_foreground(ask,"我怕尺寸不合，怎么做？","先量尺寸。",rows))
            self.assertEqual(result["used_ids"],[] if missing else ["a","b"])
            self.assertEqual(result["reply"],"先量尺寸。" if missing else text)

    def test_an_omitted_shared_phrase_is_still_audited_against_its_new_definition(self):
        async def ask(prompt,data,parse):
            if "agreements" in data and "current" in data:
                self.assertEqual(data["current_read"]["resolved_by"],"改成关窗")
                with self.assertRaises(ValueError):
                    parse(bindings("",("","active")))
                return parse(bindings("",("","replaced")))
            if "agreements" in data:
                with self.assertRaises(ValueError):
                    parse({"doc1":{"role":"execute","source":"s2","reply":"r1","faithful":True}})
                return parse({"doc1":{"role":"execute","source":"s1","reply":"r1","faithful":True}})
            if "sources" in data:
                return parse({"checks":{"doc1":[]}})
            return parse({"resolved_by":"改成关窗","limits":[]})
        result=asyncio.run(review_foreground(ask,"「收星」今天改成关窗。","把红笔收好。",
                                             {"s":"「收星」是把红笔收好。"}))
        self.assertEqual([(x["id"],x["status"]) for x in result],[("s","misused")])

    def test_resource_limit_reaches_writer_and_blind_reviewer_without_leaking_other_turns(self):
        async def ask(prompt,data,parse):
            if "archive" in data:
                return parse({"mode":"adapt","spans":{"doc1":"先检查一遍"}})
            if "sources" in data:
                self.assertEqual(data["current_read"]["limits"],["只能用一次"])
                self.assertEqual(data["sources"],["先检查一遍"])
                return parse({"reply":None})
            return parse({"resolved_by":"","limits":[]})
        result=asyncio.run(apply_foreground(ask,"只能用一次，怎么准备？","先确认。",{"a":"上次先检查一遍。"}))
        self.assertEqual(result["used_ids"],[])

    def test_speaker_and_actual_uses_are_checked_independently(self):
        sources = {"a":"甲说「落幕」代表收画。","b":"乙说「落幕」代表关投影。"}
        question = "甲发了「落幕」。"
        nominations = [{"id":"a","source_span":sources["a"],"reply_span":"先收画。","status":"supported"}]
        current_read = {"resolved_by":"","limits":[]}
        for role,binding,verdict in [
            ("contrast","different","supported"),("clarify","unknown","supported"),
            ("execute","different","misused"),("execute","unknown","misused"),
            ("execute","replaced","misused"),("execute","given",None),("execute","active","supported")
        ]:
            async def ask(prompt,data,parse):
                self.assertIn("json",prompt.lower())
                if "clause" in data:
                    self.assertEqual(data["clause"],"可别关投影。")
                    return parse({"detail":"关投影"})
                self.assertEqual(set(data["agreements"]),{"doc1","doc2"})
                if "current" in data:
                    self.assertNotIn("reply",data)
                    with self.assertRaises(ValueError):
                        parse(bindings("不存在",("甲","active"),("乙","active")))
                    return parse(bindings("甲",("甲","active"),("乙" if binding!="active" else "",binding)))
                self.assertNotIn("context",data)
                self.assertNotIn(question,str(data))
                return parse({"doc1":{"role":"execute","source":"s1","reply":"r1","faithful":True},
                              "doc2":{"role":role,"source":"s1","reply":"r2","faithful":True}})
            found=asyncio.run(verify_uses(ask,question,"先收画。可别关投影。",sources,nominations,current_read))
            self.assertEqual({e["id"]:e["status"] for e in found},
                             {"a":"supported",**({"b":verdict} if verdict else {})})

    def test_non_convention_and_unmentioned_speaker_do_not_get_credit(self):
        sources = {"a":"甲说「雪」代表擦窗。","b":"乙说「雪」代表关门。","c":"后来大家欣赏「雪」。"}
        rows = [{"id":k,"source_span":text,"reply_span":"擦窗。","status":"supported"} for k,text in sources.items()]
        async def ask(prompt,data,parse):
            if "original" in data:
                self.assertEqual(data["original"]["s1"],sources["c"])
                return parse({"status":"no_use","source":"","reply":"","reason":"只出现同一个词"})
            if "current" in data:
                return parse(bindings("甲",("甲","active"),("乙","active"),("","other")))
            return parse({"doc1":{"role":"execute","source":"s1","reply":"r1","faithful":True}})
        found=asyncio.run(verify_uses(ask,"甲说「雪」。","擦窗。其他先不动。",sources,rows,{"resolved_by":""}))
        self.assertEqual(found,rows[:1])

    def test_wrong_or_missing_speaker_cannot_execute_even_when_other_conditions_are_active(self):
        async def ask(prompt,data,parse):
            if "current" in data:
                return parse(bindings(who,(who,"active")))
            return parse({"doc1":{"role":"execute","source":"s1","reply":"r1","faithful":True}})
        for who in ("陈姐","李哥",""):
            result=asyncio.run(verify_uses(ask,who+"说「散场」。","收红布。",
                                 {"a":"陈姐：我说「散场」就是收红布。"},[],{"resolved_by":""}))
            self.assertEqual(result[0]["status"],"supported" if who=="陈姐" else "misused")

    def test_different_measures_still_compete_when_primary_evidence_links_another_sentence(self):
        sources={"a":"挪动桌子，归还人数多了三个。","b":"游客多了三个。"}
        links=[{"id":"a","reply_span":"先挪动了桌子。","status":"supported"},
               {"id":"b","reply_span":"归还人数多了三个。","status":"misused"}]
        async def ask(prompt,data,parse):
            self.assertEqual(data["disputed_sentence"],links[1]["reply_span"])
            return parse({"needed":[k for k,v in data["sources"].items() if v==sources["a"]]})
        another={"id":"a","reply_span":links[1]["reply_span"],"status":"supported"}
        found=asyncio.run(resolve_collisions(ask,"变化如何？","先挪动了桌子。归还人数多了三个。",
                                           sources,links+[another]))
        self.assertEqual(found,[links[0],another])

    def test_open_choice_requires_independent_match_and_an_exact_historical_step(self):
        current = "A 逐页核对。B 逐件核对。优先选哪个？"
        event = "我先逐件核对，发现漏了两件。"
        for match in ("A","B",None):
            async def ask(prompt,data,parse):
                if "sources" in data:
                    self.assertEqual(data["sources"]["one"],{"s1":event})
                    return parse({"id":"one","option":"B","step":"s1"})
                self.assertNotIn("选B",data["reply"])
                return parse({"option":match,"open":True,"observed":True,"faithful":True,"compatible":True})
            result=asyncio.run(apply_foreground(ask,current,"先查页面。",{"one":event}))
            self.assertEqual(result["used_ids"],["one"] if match=="B" else [])
            if match=="B":
                self.assertIn("你先逐件核对",result["reply"])
                self.assertEqual(result["evidence"][0]["source_span"],event)
            else:
                self.assertEqual(result["reply"],"先查页面。")

    def test_source_bound_translation_tracks_final_words_and_rejects_direction_change(self):
        source = "我们约好我说收星时，把右边的红笔收起来。"
        for translation, same in [("右の赤ペンをしまって。", True), ("左の赤ペンをしまって。", False)]:
            async def ask(prompt,data,parse):
                if "archive" in data:
                    return parse({"mode":"follow","spans":{"doc1":"把右边的红笔收起来。"}})
                if "step" in data:
                    return parse({"action":data["step"]})
                if "final" in data:
                    self.assertEqual(data, {"draft":"把右边的红笔收起来。","final":translation})
                    return parse({"equivalent":same})
                if "options" in data:
                    return parse({"conflicts":[]})
                return parse({"resolved_by":"","limits":[]})
            async def localize(draft, selected):
                self.assertEqual(selected,("把右边的红笔收起来。",))
                return translation
            result=asyncio.run(apply_foreground(ask,"我说「收星」。","どういう意味？",{"s":source},finalize=localize))
            self.assertEqual(result["used_ids"],["s"] if same else [])
            self.assertEqual(result["reply"],translation if same else "どういう意味？")
            if same:
                self.assertEqual(result["evidence"][0]["source_span"],"把右边的红笔收起来。")
                self.assertEqual(result["evidence"][0]["reply_span"],translation)

    def test_empty_sources_do_not_call_the_model(self):
        result=asyncio.run(apply_foreground(None,"接着呢","先等回音。",{}))
        self.assertEqual(result["reply"],"先等回音。")
        self.assertEqual(result["seen_ids"],[])

    def test_one_misuse_rejects_the_whole_edit_and_keeps_default_attribution_clean(self):
        responses=iter([{"reply":"对方因为桌上有碎纸才喊停。"},
                        {"fit":"excluded","checks":{"doc1":[{"status":"misused","source":"s1","reply":"r1"}]}}])
        async def ask(prompt, data, parser):
            if "archive" in data:
                return parser({"mode":"adapt","spans":data["archive"]})
            if "options" in data:
                return parser({"conflicts":[]})
            if "sources" not in data:
                return parser({"resolved_by":"","limits":[]})
            return parser(next(responses))
        value=asyncio.run(apply_foreground(ask,"今天喊停了","先停一下，核对还差几页。",
                                            {"old":"上回满桌碎纸。"}))
        self.assertEqual(value["decision"],"rejected")
        self.assertEqual(value["used_ids"],[])
        self.assertEqual(value["reply"],"先停一下，核对还差几页。")

    def test_identical_reply_can_still_use_a_distinctive_prior_instruction(self):
        default="把蓝匣放到四号柜。"
        responses=iter([{"reply":default},{"fit":"apply","checks":{"doc1":[{"status":"supported","source":"s2","reply":"r1"}]}}])
        async def ask(prompt,data,parser):
            self.assertNotIn("default_reply",data)
            if "original" in data:
                return parser({"status":"supported","source":"s2","reply":"r1","reason":"旧话给了当前没有的具体柜号"})
            if "archive" in data:
                return parser({"mode":"adapt","spans":data["archive"]})
            if "options" in data:
                return parser({"conflicts":[]})
            if "sources" not in data:
                return parser({"resolved_by":"","limits":[]})
            return parser(next(responses))
        result=asyncio.run(apply_foreground(ask,"她只说‘落雪’。",default,
                                             {"a":"上回聊过这个。落雪的意思是把蓝匣放到四号柜。"}))
        self.assertEqual(result["used_ids"],["a"])
        self.assertEqual(result["evidence"][0]["source_span"],"落雪的意思是把蓝匣放到四号柜。")

    def test_model_cannot_reference_an_unseen_or_wrong_sentence_number(self):
        async def ask(prompt,data,parser):
            if "archive" in data:
                return parser({"mode":"adapt","spans":data["archive"]})
            if "options" in data:
                return parser({"conflicts":[]})
            if "sources" not in data:
                return parser({"resolved_by":"","limits":[]})
            return parser({"checks":{"doc2":[{"source":"s1","reply":"r1","status":"supported"}]}})
        with self.assertRaises(ValueError):
            asyncio.run(review_foreground(ask,"接着呢","接着走。",{"x":"只停一拍。"}))

    def test_verified_but_unsolicited_old_definition_is_not_delivered(self):
        responses=iter([{"reply":"以前要留白，现在接铃。"},{"fit":"redundant","checks":{
            "doc1":[{"status":"supported","source":"s1","reply":"r1"}]}}])
        async def ask(prompt,data,parser):
            if "archive" in data:
                return parser({"mode":"adapt","spans":data["archive"]})
            if "options" in data:
                return parser({"conflicts":[]})
            if "sources" not in data:
                return parser({"resolved_by":"","limits":[]})
            return parser(next(responses))
        result=asyncio.run(apply_foreground(ask,"今天就是接铃。","直接接铃。",{"x":"以前在片尾留白。"}))
        self.assertEqual((result["reply"],result["used_ids"]),("直接接铃。",[]))

    def test_current_only_judge_cannot_see_sources_or_credit_echoed_instruction(self):
        async def ask(prompt, data, parse):
            if "sources" not in data:
                self.assertNotIn("旧约定",str(data))
                return parse({"resolved_by":"现在只贴蓝签","limits":[]})
            self.assertEqual(data["current_read"]["resolved_by"],"现在只贴蓝签")
            return parse({"checks":{"doc1":[]}})
        self.assertEqual(asyncio.run(review_foreground(ask,"现在只贴蓝签。","只贴蓝签。",{"x":"旧约定只贴蓝签。"})),[])

    def test_wrong_measure_is_removed_despite_the_same_number(self):
        current = "晚场还棋人数怎样了？"
        async def ask(prompt,data,parse):
            if "original" in data:
                self.assertNotIn("sources",data)
                return parse({"status":"no_use","source":"","reply":"","reason":"原话是旁观者，正文说归还者"})
            if "sources" not in data:
                return parse({"resolved_by":"","limits":[]})
            return parse({"checks":{"doc1":[{"status":"misused","source":"s1","reply":"r1"}]}})
        self.assertEqual(asyncio.run(review_foreground(ask,current,"周五归还的有十三人。",
                                                      {"other":"周五旁观者有十三人。"})),[])

    def test_two_overclaims_on_one_final_clause_only_credit_distinct_contributors(self):
        raw = {"x":"甲有三条，后来有五条。","y":"乙有三条，后来有五条。"}
        final = "甲从三条变五条，说明人人喜欢。"
        links = [{"id":i,"reply_span":final,"status":"misused","source_span":s} for i,s in raw.items()]
        async def ask(prompt,data,parse):
            self.assertEqual(data["disputed_sentence"],final)
            return parse({"needed":["doc1"]})
        self.assertEqual(asyncio.run(resolve_collisions(ask,"看甲的变化。",final,raw,links)),links[:1])

    def test_exact_agreement_exposes_no_distractor_and_requires_a_binding_scope(self):
        sources={"s":"我跟领班约好，说归位时只把门关上。","chaff":"周五午后院子才开门。"}
        for binding in (True,False):
            async def ask(prompt,data,parse):
                if "archive" in data:
                    return parse({"mode":"follow","spans":{"doc1":"只把门关上"}})
                if "step" in data:
                    self.assertNotIn("周五",str(data))
                    return parse({"action":"只把门关上" if binding else None})
                if "options" in data:
                    self.assertNotIn("周五",str(data))
                    return parse({"conflicts":[]})
                return parse({"resolved_by":"","limits":[]})
            result=asyncio.run(apply_foreground(ask,"领班说「归位」。","先确认一下。",sources))
            self.assertEqual(result["reply"],"只把门关上" if binding else "先确认一下。")

    def test_valid_conflict_result_with_known_transport_metadata_is_accepted(self):
        async def ask(prompt,data,parse):
            return parse({"conflicts":[],"type":"json_object"})
        self.assertTrue(asyncio.run(preserves_current(ask,"阿臻说「落雪」。","确认一下。","先停下复点页数。")))
