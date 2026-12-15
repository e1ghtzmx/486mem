import json
import unittest

from memory_framework.compared_action import (_Source, _adjacent_steps, _anchor_record, _effect_goal, _episode_record, _joined_user_action,
                                              _effects_supported, _functional_roles, _observed_effect,
                                              _parallel_outcome, _prior_sentence, _target_match, compare_transfer, read_anchor)


class TransferTests(unittest.IsolatedAsyncioTestCase):
    def test_explicit_effect_wins_and_example_stays_verbatim(self):
        history="还有别的旧事。发现漏项，及时补上。"
        self.assertEqual(_effect_goal("有没有相似的？",history,"及时补上。"), "发现漏项，及时补上。")
        self.assertEqual(_effect_goal("能减少等待吗？",history,"减少等待"),"减少等待")
        self.assertEqual(_effect_goal("希望兼顾周转效率和质量，也看看风险。",history,"及时补上。"),
                         "兼顾周转效率和质量")

    async def test_parallel_outcomes_require_two_quotes_from_the_right_sides(self):
        example, observed="不用再提醒。","工作人员不在也收对了。"
        async def ask(messages,parse,limit):
            self.assertEqual(json.loads(messages[1]["content"]),{"example_quote":example,"observed_quote":observed})
            good=dict(example_quote=example,observed_quote=observed,transition="无需现场逐个提示",effect="same")
            for bad in (dict(example_quote="无需反复核对"),dict(observed_quote=example),dict(observed_quote="")):
                with self.assertRaises(ValueError):
                    parse({**good,**bad})
            self.assertFalse(parse(dict(good,effect="different")))
            return parse(good)
        self.assertTrue(await _parallel_outcome(ask,example,observed))

    async def test_deictic_context_is_not_itself_evidence_of_a_change(self):
        lead="交接时容易卡住。"
        self.assertEqual(_prior_sentence("别的事。"+lead+"单练。后来好了。",[{"quote":"单练。"}]),lead)
        self.assertEqual(_prior_sentence("单练。后来好了。",[{"quote":"单练。"}]),"")
        async def ask(messages,parse,limit):
            self.assertEqual(json.loads(messages[1]["content"])["before"]["example"],lead)
            claim={"example_quote":lead,"observed_quote":"后来没断。","effect":"same","transition":"恢复正常"}
            with self.assertRaises(ValueError):
                parse(claim)
            return parse({**claim,"example_quote":"那里顺了。"})
        self.assertTrue(await _parallel_outcome(ask,"那里顺了。","后来没断。",prior=(lead,"衔接处总断。")))

    def test_a_common_goal_alone_cannot_substitute_for_two_functions(self):
        with self.assertRaises(ValueError):
            _functional_roles({"step_preserved":True})
        self.assertFalse(_functional_roles(dict(first_role="按标示归位",second_role="逐人提醒",step_preserved=False)))

    def test_adjacent_steps_cannot_cross_a_gap_or_admit_an_unapproved_step(self):
        steps=[{"quote":"先调慢，"},{"quote":"练交接，"},{"quote":"再加速。"}]
        text = "先调慢，练交接，再加速。"
        self.assertEqual(_adjacent_steps(steps,2,[1,2,3],text),text)
        self.assertEqual(_adjacent_steps(steps,2,[2,3],text),"练交接，再加速。")
        self.assertEqual(_adjacent_steps(steps,2,[1,2,3],"先调慢，暂停后练交接，再加速。"),"练交接，再加速。")
    def test_contiguous_steps_and_result_conditions_are_preserved_before_review(self):
        text = "我画了轮廓，分别贴好。他们都放对了。"
        steps = [{"quote":"我画了轮廓，"},{"quote":"分别贴好。"}]
        for i in (1,2):
            self.assertEqual(_joined_user_action(steps,i,text),"我画了轮廓，分别贴好。")
        other = [steps[0],{"quote":"他们贴好。"}]
        self.assertEqual(_joined_user_action(other,1,"我画了轮廓，他们贴好。"),"我画了轮廓，")
        obj = {"steps":[{"span":[1,1],"operation":"暂存"}],"outcome":"success","result_span":[3,3],
               "subject_span":[],"condition_span":[]}
        episode = _episode_record(obj,_Source("缓件先登记，急件仍立即处理。重做少了。"))
        self.assertEqual(episode["result"],"急件仍立即处理。重做少了。")
        episode = _episode_record(obj,_Source("缓件先登记。有人离场。重做少了。"))
        self.assertEqual(episode["result"],"重做少了。")
        obj["result_span"] = [3,4]
        episode = _episode_record(obj,_Source("逐人说明任务。有人误报，旁人当场指出。没有按错误做。"))
        self.assertEqual(episode["result"],"有人误报，旁人当场指出。没有按错误做。")
        obj["steps"]=[{"span":[1,1],"operation":"批量处理"},{"span":[2,2],"operation":"紧急让行"}]
        episode = _episode_record(obj,_Source("数完一排再答，叉车来时马上让路。盘点时，重数少了。"))
        self.assertEqual(episode["result"],"叉车来时马上让路。盘点时，重数少了。")
        obj["steps"]=[{"span":[2,2],"operation":"单练"}]
        episode = _episode_record(obj,_Source("乐团进入副歌会乱。先练那两拍。恢复常速后，那里没停。"))
        self.assertEqual(episode["subject"],"乐团进入副歌会乱。")
    def test_unquoted_goal_is_not_permission_to_infer_an_intervention(self):
        event = _Source("两小节之间总断。")
        entry = {"use":"open_goal","steps":[],"intent_span":[],"purpose_span":[]}
        self.assertIsNone(_anchor_record(entry, event))
        with self.assertRaises(ValueError):
            _anchor_record({**entry,"intent_span":[1,2]},event)
    async def test_singleton_step_indices_keep_the_original_bounds_and_type_checks(self):
        self.assertEqual(await self.compare(pair=([1],[1])), await self.compare(pair=(1,1)))
        for bad in ([], [1,2], [True], ["1"], [-1], [2], [[1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                await self.compare(pair=(bad,1))

    def test_candidate_cannot_redefine_the_requested_change(self):
        result = {"observation_state":"observed","requested_change":"增加参与",
                  "recorded_change":"原本沉默的人也提了问题","relevance":"direct","steps":[1]}
        self.assertEqual(_target_match(result, 1, "增加参与"), [1])
        with self.assertRaisesRegex(ValueError, "fixed target"):
            _target_match(result, 1, "减少工作中断")

    async def test_outcome_cannot_borrow_from_the_method_or_requested_result(self):
        observed = "原本沉默的人也提了问题。"
        async def ask(messages, parse, limit):
            self.assertEqual(json.loads(messages[1]["content"]), {"target":"减少工作中断","observed":observed})
            with self.assertRaises(ValueError):
                parse({"effect":"same","quote":"减少工作中断"})
            return parse({"effect":"different","quote":observed})
        self.assertFalse(await _observed_effect(ask, "减少工作中断", observed))

    async def test_each_explicit_goal_requires_its_own_observation(self):
        observed = "重大故障立刻修复。返工减少。"
        async def ask(messages, parse, limit):
            self.assertEqual(json.loads(messages[1]["content"]), {"goals":["周转效率","及时处置"],"observed":observed})
            for missing in [["返工减少。",""],["","重大故障立刻修复。"],["返工减少。","返工减少。"]]:
                self.assertFalse(parse(dict(zip(["周转效率","及时处置"],missing))))
            with self.assertRaises(ValueError):
                parse({"周转效率":"效率提高","及时处置":"重大故障立刻修复。"})
            with self.assertRaises(ValueError):
                parse({"quotes":["重大故障立刻修复。","返工减少。"]})
            return parse({"及时处置":"重大故障立刻修复。","周转效率":"返工减少。"})
        self.assertTrue(await _effects_supported(ask, "兼顾周转效率和及时处置", observed))

    async def test_aligned_steps_do_not_override_a_distinct_effect(self):
        self.assertIsNone(await self.compare(target="等得少", independent="different"))
        self.assertIsNotNone(await self.compare(target="等得少"))

    async def compare(self, use="performed", outcome="success", *, role="usable", pair=(1,1),
                      effect="direct", strict=None, strict_allowed=True, malformed=False,
                      target=None, independent="same", prepared=None):
        self.payloads=[]
        left="要怎样避免排队？" if use=="open_goal" else "先分组取号。按号码入场。"
        right="剧场在门口分组发号。观众等的时间缩短。"
        async def ask(messages, parse, limit):
            body=json.loads(messages[1]["content"])
            self.payloads.append(body)
            if "clauses" in body:
                if body["clauses"][0]["text"]==left[:len(body["clauses"][0]["text"])]:
                    steps=[] if use in ("absent","open_goal") else [{"span":[1,1],"operation":"分组发号"}]
                    return parse({"use":use,"steps":steps,"intent_span":[1,1] if use!="performed" else [],"purpose_span":[]})
                if malformed:
                    raise ValueError("invalid candidate")
                return parse({"steps":[{"span":[1,1],"operation":"分组发号"}],"outcome":outcome,
                              "subject_span":[1,1],"result_span":[2,2],"condition_span":[]})
            if "first_steps" in body:
                obj={"first":pair[0],"second":pair[1],"first_operation":"取号","second_operation":"取号",
                     "mechanism_match":"same_intervention" if pair[1] else "different_intervention"}
                if strict:
                    obj["entire_claim_supported"]=strict_allowed
                return parse(obj)
            if "甲" in body:
                return parse({"step_preserved":True})
            if set(body)=={"target","observed"}:
                return parse({"effect":independent, "quote":body["observed"]})
            return parse({"observation_state":"observed","requested_change":"等得少","recorded_change":"等待时间变化",
                          "relevance":effect,"steps":[1]})
        return await compare_transfer(ask,"之前有过类似的情况吗？",left,right,role,asserted_method=strict,
                                      target=target,prepared=prepared)

    async def test_one_anchor_read_is_shared_without_reusing_a_candidate_or_verdict(self):
        async def read(messages, parse, limit):
            return parse({"use":"performed","steps":[{"span":[1,1],"operation":"先取号"}],
                          "intent_span":[],"purpose_span":[]})
        prepared=await read_anchor(read,"先分组取号。按号码入场。")
        for effect in ("direct","different"):
            result=await self.compare(prepared=prepared,effect=effect)
            self.assertEqual(result is not None,effect=="direct")
            clauses=[body["clauses"] for body in self.payloads if "clauses" in body]
            self.assertEqual(len(clauses),1)
            self.assertEqual(clauses[0][0]["text"],"剧场在门口分组发号。")
        with self.assertRaises(ValueError):
            await self.compare(prepared=prepared,malformed=True)
        self.assertIsNone(await self.compare(prepared=prepared,outcome="failure"))

    async def test_another_excerpt_cannot_inherit_the_whole_messages_action(self):
        async def whole(messages, parse, limit):
            return parse({"use":"performed","steps":[{"span":[3,3],"operation":"引导到院内"}],
                          "intent_span":[],"purpose_span":[]})
        prepared=await read_anchor(whole,"先分组取号。按号码入场。另一次引导到院内。")
        result=await self.compare(prepared=prepared)
        self.assertEqual(result["correspondence"]["anchor_step"],"先分组取号。")
        self.assertEqual(sum("clauses" in body for body in self.payloads),2)

    async def test_no_intervention_cannot_be_reinterpreted_on_the_next_page(self):
        async def absent(messages, parse, limit):
            return parse(dict(use="absent",steps=[],intent_span=[],purpose_span=[]))
        prepared=await read_anchor(absent,"先分组取号。按号码入场。")
        for role in ("usable","counterexample"):
            self.assertIsNone(await self.compare(prepared=prepared,role=role))
            self.assertEqual(self.payloads,[])

    async def test_open_goal_retains_future_tense_and_does_not_require_a_chosen_method(self):
        fact=await self.compare("open_goal",pair=(0,1))
        self.assertEqual(fact["anchor_use"]["proposal_kind"],"goal")
        self.assertEqual(fact["correspondence"],{"anchor_step":"要怎样避免排队？",
                         "candidate_step":"剧场在门口分组发号。","observed":"观众等的时间缩短。"})
        self.assertEqual(fact["subject_quote"],"剧场在门口分组发号。")

    async def test_actual_failure_or_unknown_cannot_count_as_a_success(self):
        self.assertIsNone(await self.compare(outcome="failure"))
        self.assertEqual(len(self.payloads),2)
        self.assertIsNone(await self.compare(outcome="unknown",role="counterexample"))

    async def test_same_action_with_different_effect_and_same_effect_with_different_action_are_rejected(self):
        self.assertIsNone(await self.compare(effect="different"))
        self.assertIsNone(await self.compare(pair=(0,0)))

    async def test_strict_claim_may_not_be_narrowed(self):
        self.assertIsNone(await self.compare(strict="一定有效",strict_allowed=False))
        self.assertEqual((await self.compare(strict="分组取号"))["shared_action"],"分组取号")

    async def test_missing_anchor_is_decisive_but_undecided_errors_are_visible(self):
        self.assertIsNone(await self.compare("absent",malformed=True))
        with self.assertRaises(ValueError):
            await self.compare("performed",malformed=True)
