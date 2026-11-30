import json
import unittest

from examples.candidate_rerank import (
    grounding_messages,
    needs_outcome_recheck,
    outcome_recheck_messages,
    parse_grounding,
    parse_rerank,
    parse_scope,
    reconcile_outcome,
    rerank_messages,
    scope_messages,
)


class CandidateRerankTest(unittest.TestCase):
    def setUp(self):
        self.context = "练琴时两段总接不上。先单练接点，再连前后段。恢复原速后通过。"
        self.question = "哪段别的话题里的旧事做法相通？"
        self.candidates = [
            {"id": "b", "text": "只练半速接点。原速仍失败。", "score": 90, "expected": "failed"},
            {"id": "a", "text": "交棒总掉。单练交棒，再连前后段。恢复常速后成功。", "score": 10},
        ]
        self.selected = {
            "id": "a", "role": "usable", "shared_action": "单练接点再连接前后动作",
            "anchor_span_ids": [2, 3], "candidate_span_ids": [2, 3],
            "unverified": ["新场景是否允许按实际速度检验？"],
        }

    def parsed(self, selected=None, **overrides):
        return parse_rerank(
            {"selections": [self.selected if selected is None else selected]},
            overrides.get("question", self.question), overrides.get("context", self.context),
            overrides.get("task", "transfer"), overrides.get("candidates", self.candidates),
        )

    def test_prompt_uses_sorted_originals_without_ranks_or_gold(self):
        data = json.loads(rerank_messages(self.question, self.context, "transfer", self.candidates)[1]["content"])
        self.assertEqual(data["question"], self.question)
        self.assertEqual(data["context"], self.context)
        self.assertEqual(data["candidates"], [
            {"id": "a", "text": self.candidates[1]["text"], "spans": [
                {"id": 1, "text": "交棒总掉。"},
                {"id": 2, "text": "单练交棒，再连前后段。"},
                {"id": 3, "text": "恢复常速后成功。"},
            ]},
            {"id": "b", "text": self.candidates[0]["text"], "spans": [
                {"id": 1, "text": "只练半速接点。"}, {"id": 2, "text": "原速仍失败。"},
            ]},
        ])
        self.assertEqual(data["anchor_spans"], [
            {"id": 1, "text": "练琴时两段总接不上。"},
            {"id": 2, "text": "先单练接点，再连前后段。"},
            {"id": 3, "text": "恢复原速后通过。"},
        ])
        self.assertEqual(set(data), {"question", "context", "anchor_spans", "candidates"})

    def test_resolves_both_originals_without_synthesized_facts(self):
        result = self.parsed()["selections"][0]
        self.assertEqual(result, {
            "id": "a", "role": "usable", "shared_action": self.selected["shared_action"],
            "anchor_quote": "先单练接点，再连前后段。恢复原速后通过。",
            "quote": "单练交棒，再连前后段。恢复常速后成功。",
            "unverified": self.selected["unverified"],
        })
        self.assertIn(result["anchor_quote"], self.context)
        self.assertIn(result["quote"], self.candidates[1]["text"])
        for change in ({"id": "absent"}, {"role": "irrelevant"}, {"shared_action": " "},
                       {"shared_action": "长" * 101}, {"conditions": "双方速度完全相同"},
                       {"result": "从此不会失败"}, {"quote": "模型自行改写的原话"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parsed({**self.selected, **change})

    def test_span_indices_are_nonempty_bounded_contiguous_integers(self):
        invalid = ([], [0], [True], [1.0], ["1"], [2, 1], [1, 3], [1, 1], [4], [-1], "1", None)
        for field in ("anchor_span_ids", "candidate_span_ids"):
            for indices in invalid:
                with self.subTest(field=field, indices=indices), self.assertRaises(ValueError):
                    self.parsed({**self.selected, field: indices})
        with self.assertRaises(ValueError):
            self.parsed({**self.selected, "id": "b", "candidate_span_ids": [2, 3]})

    def test_unverified_conditions_remain_separate_and_bounded(self):
        self.assertEqual(self.parsed({**self.selected, "unverified": []})["selections"][0]["unverified"], [])
        for unknowns in ("条件未知", [""], [" "], ["长" * 101], [None], ["同一前提"] * 2,
                         ["一", "二", "三", "四"]):
            with self.subTest(unknowns=unknowns), self.assertRaises(ValueError):
                self.parsed({**self.selected, "unverified": unknowns})

    def test_empty_uncertain_and_recall_roles(self):
        self.assertEqual(parse_rerank({"selections": []}, "", "", "transfer", []), {"selections": []})
        uncertain = {**self.selected, "role": "uncertain", "anchor_span_ids": []}
        self.assertEqual(self.parsed(uncertain)["selections"][0]["anchor_quote"], "")
        recall = {**self.selected, "anchor_span_ids": []}
        self.assertEqual(self.parsed(recall, task="recall", context="")["selections"][0]["anchor_quote"], "")
        with self.assertRaises(ValueError):
            self.parsed(task="recall")
        with self.assertRaises(ValueError):
            self.parsed(uncertain, task="recall")
        with self.assertRaises(ValueError):
            self.parsed(task="unknown")

    def test_distinct_bounded_selections_and_consistent_union(self):
        for choices in ([self.selected] * 2, [self.selected] * 4):
            with self.subTest(count=len(choices)), self.assertRaises(ValueError):
                parse_rerank({"selections": choices}, "", self.context, "transfer", self.candidates)
        with self.assertRaises(ValueError):
            rerank_messages("", "", "transfer", self.candidates + [{"id": "a", "text": "另一段"}])
        with self.assertRaises(ValueError):
            rerank_messages("", "", "transfer", [{"id": str(i), "text": "记录"} for i in range(17)])

    def test_grounding_sees_selected_evidence_without_unquoted_context(self):
        result = self.parsed()
        messages = grounding_messages(self.question, "transfer", result)
        data = json.loads(messages[1]["content"])
        evidence = [{key: row[key] for key in ("id", "shared_action", "anchor_quote", "quote")}
                    for row in result["selections"]]
        self.assertEqual(data, {"question": self.question, "task": "transfer", "selections": evidence})
        self.assertNotIn("练琴时两段总接不上", json.dumps(data, ensure_ascii=False))
        self.assertNotIn("只练半速接点", json.dumps(data, ensure_ascii=False))

    def grounding_check(self, **overrides):
        return {
            "id": "a", "anchor_action_quote": "先单练接点，再连前后段。",
            "candidate_action_quote": "单练交棒，再连前后段。", "relation": "supported",
            "outcome": "success", "outcome_quote": "恢复常速后成功。",
            "reason": "双方引文包含共同操作，候选记载实际成功", **overrides,
        }

    def test_rejection_preserves_remaining_order_and_cannot_upgrade_roles(self):
        first = self.parsed()["selections"][0]
        second = self.parsed({**self.selected, "id": "b", "role": "counterexample", "candidate_span_ids": [1, 2]})["selections"][0]
        third = {**first, "id": "c", "role": "uncertain", "quote": "单练交棒，再连前后段。",
                 "unverified": ["结果是否符合预期？"]}
        result = {"selections": [first, second, third]}
        checks = [
            self.grounding_check(id="c", outcome="unknown", outcome_quote="", reason="候选没有结果"),
            self.grounding_check(relation="unsupported", reason="引用未支持共同做法"),
            self.grounding_check(id="b", candidate_action_quote="只练半速接点。",
                                 outcome="failure", outcome_quote="原速仍失败。", reason="原话支持失败边界"),
        ]
        reviewed = parse_grounding({"checks": checks}, result, "transfer")
        self.assertEqual(reviewed["selections"], [second, third])
        self.assertEqual(reviewed["checks"], [{**row, "supported": approved}
                                             for row, approved in zip(checks, (True, False, True))])
        self.assertEqual(result["selections"], [first, second, third])
        with self.assertRaises(ValueError):
            parse_grounding({"checks": [{**checks[0], "role": "usable"}, *checks[1:]]}, result, "transfer")

    def test_grounding_requires_one_valid_verdict_for_every_selection(self):
        result = self.parsed()
        valid = self.grounding_check()
        invalid_checks = [[], [valid, valid], [{**valid, "id": "outside"}],
                          [{**valid, "relation": True}], [{**valid, "outcome": "maybe"}],
                          [{**valid, "reason": " "}], [{**valid, "reason": "长" * 121}],
                          [{"id": "a", "supported": True, "reason": "旧版布尔裁决"}]]
        for checks in invalid_checks:
            with self.subTest(checks=checks), self.assertRaises(ValueError):
                parse_grounding({"checks": checks}, result, "transfer")
        self.assertEqual(parse_grounding({"checks": []}, {"selections": []}, "transfer"),
                         {"selections": [], "checks": []})
        with self.assertRaises(ValueError):
            parse_grounding({"checks": [valid]}, result, "unknown")

    def test_same_method_failure_cannot_validate_usable_or_success_a_counterexample(self):
        failed = self.parsed({**self.selected, "id": "b", "candidate_span_ids": [1, 2]})
        failure_check = self.grounding_check(id="b", candidate_action_quote="只练半速接点。",
                                            outcome="failure", outcome_quote="原速仍失败。")
        reviewed = parse_grounding({"checks": [failure_check]}, failed, "transfer")
        self.assertEqual(reviewed["selections"], [])
        self.assertFalse(reviewed["checks"][0]["supported"])
        wrong_counterexample = self.parsed({**self.selected, "role": "counterexample"})
        reviewed = parse_grounding({"checks": [self.grounding_check()]}, wrong_counterexample, "transfer")
        self.assertEqual(reviewed["selections"], [])
        self.assertFalse(reviewed["checks"][0]["supported"])

    def test_action_and_outcome_proofs_must_exist_in_the_attached_side(self):
        result = self.parsed()
        changes = [
            {"anchor_action_quote": ""}, {"candidate_action_quote": ""},
            {"anchor_action_quote": "练琴时两段总接不上。"},
            {"candidate_action_quote": "先单练接点，再连前后段。"},
            {"outcome_quote": ""}, {"outcome_quote": "恢复原速后通过。"},
            {"outcome": "unknown", "outcome_quote": "恢复常速后成功。"},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_grounding({"checks": [self.grounding_check(**change)]}, result, "transfer")

    def disputed_delivery(self):
        action = "我们核对了送货地点。"
        goal = "新单说今天应送北门。"
        final = "当天货物送到了北门。"
        row = {**self.parsed()["selections"][0], "quote": action + goal + final,
               "anchor_quote": "我和对方核对了取物地点。", "shared_action": "核对交接地点"}
        one = {"selections": [row]}
        check = self.grounding_check(anchor_action_quote="核对了取物地点", candidate_action_quote=action,
                                     outcome="failure", outcome_quote=final)
        return one, parse_grounding({"checks": [check]}, one, "transfer"), goal, final

    def test_disputed_outcome_reads_only_original_and_proceeds_to_scope(self):
        one, base, goal, final = self.disputed_delivery()
        row, = one["selections"]
        self.assertTrue(needs_outcome_recheck(one, base))
        self.assertEqual(json.loads(outcome_recheck_messages(one)[1]["content"]), {"candidate": row["quote"]})
        fixed = reconcile_outcome({"final_quote": final, "goal_quote": goal, "verdict": "met"},
                                  result=one, base_review=base)
        self.assertEqual(fixed["selections"], [row])
        self.assertEqual(fixed["checks"][0]["outcome"], "success")
        self.assertEqual(fixed["checks"][0]["outcome_quote"], row["quote"])
        self.assertEqual(base["checks"][0]["outcome"], "failure")
        decision = {"requested_effect": "缩短运送耗时", "observed_effect": "货物送到指定地点", "match": "different"}
        self.assertEqual(parse_scope(self.scope_input(goal_check=decision), one, "transfer", fixed)["selections"], [])

    def test_missing_wrong_or_adverse_outcome_cannot_be_promoted(self):
        one, base, goal, final = self.disputed_delivery()
        for verdict, final_quote in (("unknown", ""), ("unmet", final)):
            review = reconcile_outcome({"verdict": verdict, "goal_quote": goal, "final_quote": final_quote},
                                       result=one, base_review=base)
            self.assertIs(review, base)
        proof = {"verdict": "met", "goal_quote": goal, "final_quote": final}
        for change in ({"goal_quote": ""}, {"final_quote": ""}, {"final_quote": "从其他记录带来的证据"},
                       {"goal_quote": one["selections"][0]["anchor_quote"]}, {"verdict": "success"},
                       {"goal_quote": 1}, {"role": "usable"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reconcile_outcome({**proof, **change}, result=one, base_review=base)

    def test_only_an_outcome_dispute_on_a_proposed_success_is_eligible(self):
        one, base, _, _ = self.disputed_delivery()
        row, = one["selections"]
        check, = base["checks"]
        for row_changes, check_changes in (
                ({"role": "counterexample"}, {}), ({"role": "uncertain"}, {}), ({}, {"outcome": "success"}),
                ({}, {"outcome": "unknown"}), ({}, {"relation": "unsupported"}), ({}, {"id": "other"}),
                ({}, {"anchor_action_quote": ""}), ({}, {"candidate_action_quote": ""})):
            with self.subTest(row=row_changes, check=check_changes):
                result = {"selections": [{**row, **row_changes}]}
                reviewed = {**base, "checks": [{**check, **check_changes}]}
                self.assertFalse(needs_outcome_recheck(result, reviewed))
                self.assertIs(reconcile_outcome({}, result=result, base_review=reviewed), reviewed)

    def test_recall_can_retrieve_failure_without_using_background_as_evidence(self):
        result = self.parsed({**self.selected, "id": "b", "anchor_span_ids": [], "candidate_span_ids": [1, 2]}, task="recall")
        check = self.grounding_check(id="b", anchor_action_quote="", candidate_action_quote="只练半速接点。",
                                     outcome="failure", outcome_quote="原速仍失败。")
        reviewed = parse_grounding({"checks": [check]}, result, "recall")
        self.assertEqual(reviewed["selections"], result["selections"])
        self.assertTrue(reviewed["checks"][0]["supported"])
        with self.assertRaises(ValueError):
            parse_grounding({"checks": [{**check, "anchor_action_quote": self.context}]}, result, "recall")

    def test_uncertain_requires_unknown_outcome_and_is_never_upgraded(self):
        result = self.parsed({**self.selected, "role": "uncertain"})
        for outcome, quote in (("success", "恢复常速后成功。"), ("unknown", "")):
            with self.subTest(outcome=outcome):
                check = self.grounding_check(outcome=outcome, outcome_quote=quote, relation="unsupported")
                reviewed = parse_grounding({"checks": [check]}, result, "transfer")
                self.assertEqual(reviewed["selections"], result["selections"] if outcome == "unknown" else [])
                if reviewed["selections"]:
                    self.assertEqual(reviewed["selections"][0]["role"], "uncertain")

    def test_legal_source_span_is_not_automatically_semantic_approval(self):
        provisional = self.parsed({**self.selected, "anchor_span_ids": [1]})
        self.assertEqual(provisional["selections"][0]["anchor_quote"], "练琴时两段总接不上。")
        reviewed = parse_grounding({"checks": [
            self.grounding_check(anchor_action_quote="", relation="unsupported", reason="锚点只有问题，没有共同操作"),
        ]}, provisional, "transfer")
        self.assertEqual(reviewed["selections"], [])

    def scope_input(self, **changes):
        goal = {"requested_effect": "常速衔接成功", "observed_effect": "恢复常速后成功", "match": "direct"}
        return {"checks": [{"id": "a", "qualifiers": [], "observed_result": "", "goal_check": goal, **changes}]}

    def test_scope_does_not_approve_an_unrelated_method_or_reverse_known_failure(self):
        for check in (self.grounding_check(relation="unsupported"),
                      self.grounding_check(id="b", candidate_action_quote="只练半速接点。",
                                           outcome="failure", outcome_quote="原速仍失败。")):
            one = (self.parsed() if check["id"] == "a" else
                   self.parsed({**self.selected, "id": "b", "candidate_span_ids": [1, 2]}))
            with self.subTest(check=check):
                base = parse_grounding({"checks": [check]}, one, "transfer")
                raw = self.scope_input(id=check["id"])
                if check["outcome"] == "failure":
                    raw["checks"][0]["goal_check"] = None
                review = parse_scope(raw, one, "transfer", base)
                self.assertEqual(review["selections"], [])
                self.assertEqual(review["checks"][0]["relation"], check["relation"])
                self.assertEqual(review["checks"][0]["outcome"], check["outcome"])
                with self.assertRaises(ValueError):
                    raw["checks"][0]["observed_result"] = check["outcome_quote"]
                    parse_scope(raw, one, "transfer", base)

    def test_scope_checks_supported_and_contradicted_qualifiers_independently(self):
        one = self.parsed({**self.selected, "shared_action": "连上前后段，在常速下通过"})
        base = parse_grounding({"checks": [self.grounding_check()]}, one, "transfer")
        valid = {"claim": "在常速下", "verdict": "established", "anchor_evidence": "恢复原速后通过",
                 "candidate_evidence": "恢复常速后成功"}
        self.assertEqual(parse_scope(self.scope_input(qualifiers=[valid]), one, "transfer", base)["selections"],
                         one["selections"])
        for qualifiers in ([{**valid, "anchor_evidence": ""}], [{**valid, "candidate_evidence": ""}],
                           [{**valid, "verdict": "contradicted"}], [{**valid, "verdict": "unproven"}],
                           [valid, {**valid, "claim": "前后段", "verdict": "unproven"}]):
            with self.subTest(qualifiers=qualifiers):
                review = parse_scope(self.scope_input(qualifiers=qualifiers), one, "transfer", base)
                self.assertEqual(review["selections"], [])
                self.assertEqual(review["checks"][0]["outcome_quote"], "恢复常速后成功。")
        for bad in ([{**valid, "anchor_evidence": "恢复常速后成功"}], [{**valid, "claim": "每次"}],
                    [valid, valid], [{**valid, "verdict": "maybe"}], [{k: v for k, v in valid.items() if k != "verdict"}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_scope(self.scope_input(qualifiers=bad), one, "transfer", base)

    def test_scope_can_recover_an_observed_participation_result_from_unknown(self):
        action, effect = "组织者请人匿名填写意见。", "原本沉默的人也交了意见。"
        check = self.grounding_check(anchor_action_quote="匿名交纸条", candidate_action_quote="请人匿名填写意见",
                                     outcome="unknown", outcome_quote="")
        for quote, observed in ((action, ""), (action + effect, effect)):
            with self.subTest(quote=quote):
                row = {**self.parsed()["selections"][0], "anchor_quote": "大家匿名交纸条。",
                       "quote": quote, "shared_action": "匿名提交意见"}
                one = {"selections": [row]}
                base = parse_grounding({"checks": [check]}, one, "transfer")
                goal = {"requested_effect": "增加参与", "observed_effect": observed,
                        "match": "direct" if observed else "insufficient"}
                review = parse_scope(self.scope_input(observed_result=observed, goal_check=goal), one, "transfer", base)
                self.assertEqual(review["selections"], [row] if observed else [])
                self.assertEqual(review["checks"][0]["outcome"], "success" if observed else "unknown")
                self.assertEqual(review["checks"][0]["outcome_quote"], observed)
                if not observed:
                    with self.assertRaises(ValueError):
                        parse_scope(self.scope_input(observed_result=effect, goal_check=goal), one, "transfer", base)

    def test_participation_evidence_keeps_its_outcome_across_different_goals(self):
        effect = "原本沉默的人也交了意见。"
        row = {**self.parsed()["selections"][0], "anchor_quote": "大家把问题写下来。",
               "quote": "大家把建议写在同一张表里。" + effect, "shared_action": "集中写下问题"}
        one = {"selections": [row]}
        for prior in ("success", "unknown"):
            base = parse_grounding({"checks": [self.grounding_check(
                anchor_action_quote="把问题写下来", candidate_action_quote="把建议写在同一张表里",
                outcome=prior, outcome_quote=effect if prior == "success" else "",
            )]}, one, "transfer")
            for requested, match in (("让更多人参与", "direct"), ("减少工作中断", "different")):
                goal = {"requested_effect": requested, "observed_effect": "之前沉默者提交了意见", "match": match}
                with self.subTest(prior=prior, requested=requested):
                    raw = self.scope_input(observed_result=effect if prior == "unknown" else "", goal_check=goal)
                    reviewed = parse_scope(raw, one, "transfer", base)
                    self.assertEqual(reviewed["selections"], [row] if match == "direct" else [])
                    self.assertEqual(reviewed["checks"][0]["outcome"], "success")
                    self.assertEqual(reviewed["checks"][0]["outcome_quote"], effect)
                    self.assertEqual(reviewed["checks"][0]["goal_check"], goal)

    def test_goal_comparison_needs_a_requested_effect_and_source_result(self):
        one = self.parsed()
        base = parse_grounding({"checks": [self.grounding_check()]}, one, "transfer")
        goal = self.scope_input()["checks"][0]["goal_check"]
        for invalid in (None, {}, {**goal, "requested_effect": " "}, {**goal, "requested_effect": "长" * 121},
                        {**goal, "observed_effect": ""}, {**goal, "match": "maybe"},
                        {**goal, "observed_effect": "长" * 121}, {**goal, "role": "usable"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_scope(self.scope_input(goal_check=invalid), one, "transfer", base)
        unknown = parse_grounding({"checks": [self.grounding_check(outcome="unknown", outcome_quote="")]},
                                  one, "transfer")
        for match in ("direct", "different"):
            with self.subTest(match=match), self.assertRaises(ValueError):
                parse_scope(self.scope_input(goal_check={**goal, "match": match}), one, "transfer", unknown)

    def test_failure_remains_a_counterexample_without_a_positive_goal_match(self):
        one = self.parsed({**self.selected, "id": "b", "role": "counterexample", "candidate_span_ids": [1, 2]})
        failure = self.grounding_check(id="b", candidate_action_quote="只练半速接点。",
                                       outcome="failure", outcome_quote="原速仍失败。")
        base = parse_grounding({"checks": [failure]}, one, "transfer")
        self.assertEqual(parse_scope(self.scope_input(id="b", goal_check=None), one, "transfer", base)["selections"],
                         one["selections"])
        with self.assertRaises(ValueError):
            parse_scope(self.scope_input(id="b"), one, "transfer", base)

    def test_scope_recall_needs_only_candidate_support(self):
        one = self.parsed({**self.selected, "shared_action": "恢复常速后成功", "anchor_span_ids": []}, task="recall")
        base = parse_grounding({"checks": [self.grounding_check(anchor_action_quote="")]}, one, "recall")
        qualifier = {"claim": "恢复常速后", "verdict": "established", "candidate_evidence": "恢复常速后成功",
                     "anchor_evidence": ""}
        review = parse_scope(self.scope_input(qualifiers=[qualifier], goal_check=None), one, "recall", base)
        self.assertEqual(review["selections"], one["selections"])
        with self.assertRaises(ValueError):
            parse_scope(self.scope_input(qualifiers=[{**qualifier, "anchor_evidence": "常速"}], goal_check=None),
                        one, "recall", base)
        with self.assertRaises(ValueError):
            parse_scope(self.scope_input(), one, "recall", base)

    def test_recall_checks_qualifiers_against_a_single_source(self):
        one = self.parsed({**self.selected, "anchor_span_ids": [], "shared_action": "恢复常速后成功"}, task="recall")
        base = parse_grounding({"checks": [self.grounding_check(anchor_action_quote="")]}, one, "recall")
        messages = scope_messages(self.question, "recall", one, base)
        item = json.loads(messages[1]["content"])["items"][0]
        self.assertEqual(set(item), {"id", "claim_text", "candidate", "prior_outcome"})
        qualifier = {"claim": "恢复常速后", "candidate_evidence": "恢复常速后成功", "verdict": "established"}
        raw = {"checks": [{"id": "a", "qualifiers": [qualifier], "observed_result": ""}]}
        self.assertEqual(parse_scope(raw, one, "recall", base)["selections"], one["selections"])
        with self.assertRaises(ValueError):
            parse_scope(raw, one, "transfer", base)
        qualifier["verdict"] = "unproven"
        self.assertEqual(parse_scope(raw, one, "recall", base)["selections"], [])
        qualifier["candidate_evidence"] = "这是另一条档案的话"
        with self.assertRaises(ValueError):
            parse_scope(raw, one, "recall", base)

    def test_scope_hides_proposed_role_and_prior_approval_and_requires_matching_ids(self):
        one = self.parsed()
        base = parse_grounding({"checks": [self.grounding_check()]}, one, "transfer")
        data = json.loads(scope_messages(self.question, "transfer", one, base)[1]["content"])
        serialized = json.dumps(data, ensure_ascii=False)
        for field in ('"role":', '"supported":', '"unverified":'):
            self.assertNotIn(field, serialized)
        for invalid in ({"checks": []}, self.scope_input(id="elsewhere"), {"checks": self.scope_input()["checks"] * 2}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_scope(invalid, one, "transfer", base)
