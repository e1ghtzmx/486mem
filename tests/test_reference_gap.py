import json
import unittest

from memory_framework.experience_reference import (
    dialogue_choices, parse_reference, reference_choices, reference_messages, reference_window, subject_review,
)


class ReferenceGapTests(unittest.TestCase):
    def test_group_all_sentences_before_selecting(self):
        recent=[dict(event_id="first",kind="user_message",text="我用大字排版。"),
                dict(event_id="second",kind="user_message",text="我给队伍分了组。第二天集合快了。两个都想聊。")]
        _,parse=dialogue_choices("这次呢？",recent)
        response=dict(roles=["start","start","more","other"],pick=0,cue="",current_quote="")
        result=parse(response)
        self.assertEqual(result["status"],"ambiguous")
        self.assertEqual([r["event_id"] for r in result["references"]],["first","second"])
        for invalid in (dict(roles=["start","other"]),dict(roles=["start","more","more","other"]),
                        dict(pick=2,cue="这次"),dict(pick=2,cue="两个都想聊"),dict(pick=3,cue="第二天")):
            with self.subTest(invalid), self.assertRaises(ValueError):
                parse({**response,**invalid})

    def test_two_events_one_source_and_a_separate_selection(self):
        recent=[dict(event_id="s",kind="user_message",text="海报用了大字。另一次，拿贴纸分组。第二天集合快了。"),
                dict(event_id="c",kind="user_message",text="讲分组吧。")]
        _,parse=dialogue_choices("这次呢？",recent)
        selected=dict(roles=["start","start","more","choice"],pick=2,cue="分组",current_quote="")
        self.assertEqual(parse(selected)["references"],[dict(event_id="s",quote="另一次，拿贴纸分组。第二天集合快了。")])
        for bad in (dict(pick=1),dict(roles=["start","more","more","choice"],pick=1)):
            with self.assertRaises(ValueError):
                parse({**selected,**bad})

    def test_subject_review_is_not_a_grant_to_choose(self):
        rows=[dict(event_id="s",kind="user_message",text="我在厨房试灯。另一次搬家，我在楼道试灯。")]
        for question,subject in [("今回の照明のやり方は？","照明"),("这次试灯的步骤呢？","试灯")]:
            messages,parse=reference_choices(question,rows)
            review=subject_review(question,messages)
            original=json.loads(messages[1]["content"])
            self.assertEqual(json.loads(review[1]["content"]),dict(original,subject=subject))
            self.assertEqual(parse(dict(events=[1,2],pick=0,cue=""))["status"],"ambiguous")
        for q in ("这次","今回のやり方は？","今回のどちらの話？","这次两件的结果呢？"):
            self.assertIsNone(subject_review(q,messages))

    def test_clarification_uses_complete_distinguishing_clauses(self):
        rows=[dict(event_id=str(i),kind="user_message",text=text) for i,text in
              enumerate(["当时在门口，先试了试白天能不能读清指路牌上的五个字。",
                         "当时在门口，试了借书登记。之后才正式开放。"])]
        _,choose=reference_choices("这次呢？",rows)
        result=choose(dict(events=[1,2],pick=0,cue=""))
        self.assertEqual([item["quote"] for item in result["references"]],
                         ["先试了试白天能不能读清指路牌上的五个字","试了借书登记"])

    def test_selection_binds_the_choice_to_an_actual_user_phrase(self):
        row=dict(event_id="s",kind="user_message",text="我试印了样张。另一次搬家，给箱子贴色标。")
        _,choose=reference_choices("这次搬家呢？",[row])
        undecided=choose(dict(events=[2],pick=0,cue=""))
        self.assertEqual(undecided["status"],"ambiguous")
        self.assertEqual(len(undecided["references"]),2)
        self.assertEqual(choose(dict(events=[1,2],pick=2,cue="搬家"))["references"],
                         [{"event_id":"s","quote":"另一次搬家，给箱子贴色标。"}])
        for wrong in ("","这次","箱子","另一件"):
            with self.assertRaises(ValueError):
                choose(dict(events=[1,2],pick=2,cue=wrong))

    def test_selection_message_must_be_after_the_events(self):
        rows=[dict(event_id=str(i),kind="user_message",text=text) for i,text in
              enumerate(["我想选蓝色。","试印了一份。","先摆了一盆花。","改选花盆。"])]
        _,choose=reference_choices("这次呢？",rows)
        self.assertEqual(choose(dict(events=[2,3],pick=3,cue="改选花盆"))["references"][0]["event_id"],"2")
        for pick,cue in ((1,"改选花盆"),(2,"我想选蓝色"),(3,"摆了一盆花")):
            with self.assertRaises(ValueError):
                choose(dict(events=[2,3],pick=pick,cue=cue))

    def test_latest_literal_choice_is_unique_and_cannot_be_negated_or_stale(self):
        for last,selected in [("先聊试印。","0"),("等等，改选花盆吧。","1"),("改选门口。",None),
                              ("不要选花盆。",None),("改选试印吗？",None)]:
            rows=[dict(event_id=str(i),kind="user_message",text=text) for i,text in
                  enumerate(["门口试印了两张。","门口放了花盆。","先聊试印。",last])]
            _,choose=reference_choices("这次呢？",rows)
            result=choose(dict(events=[1,2],pick=0,cue=""))
            if selected is None:
                self.assertEqual(result["status"],"ambiguous")
            else:
                self.assertEqual(result["references"][0]["event_id"],selected)
    def test_one_record_with_an_explicit_second_event_cannot_supply_a_combined_quote(self):
        text="口琴课分段练。另一次搬家，给箱子贴色标。"
        rows=[dict(event_id="source",kind="user_message",text=text)]
        question="这次搬家呢？"
        prompt=json.loads(reference_messages(question,rows,numbered=True)[1]["content"])["previous"][0]
        self.assertNotIn("whole",prompt)
        self.assertEqual(prompt["episodes"],[[1,1],[2,3]])
        spans=dict(matches=[dict(event_id="source",first=1,last=3,label=2)],pick=1,current_quote="")
        literal=dict(episodes=[dict(event_id="source",quote=text,label="搬家")],picked_label="",current_quote="")
        for bad in (spans,literal):
            with self.assertRaises(ValueError):
                parse_reference(bad,rows,question)
        spans["matches"][0]["first"]=2
        self.assertEqual(parse_reference(spans,rows,question)["references"],
                         [{"event_id":"source","quote":"另一次搬家，给箱子贴色标。"}])

    def test_a_later_step_does_not_create_a_new_event(self):
        row=dict(event_id="s",kind="user_message",text="试印了一份。第二天，改好后全印了。")
        payload=json.loads(reference_messages("这次呢？",[row],numbered=True)[1]["content"])
        self.assertEqual(payload["previous"][0]["whole"],[1,3])

    def test_old_named_episode_remains_visible_but_is_separated_from_this_exchange(self):
        times = ["2026-11-01T09:00:00+00:00", "2026-11-21T10:00:00+00:00", "2026-11-21T10:02:00+00:00"]
        originals = ["去年提过两间琴房。", "我们在礼堂排练投影。", "昨天还测试了灯光。"]
        rows = [dict(event_id=str(i), kind="user_message", text=text, occurred_at=time)
                for i,(time,text) in enumerate(zip(times,originals))]
        history = json.loads(reference_messages("这次是哪件？", rows)[1]["content"])["previous"]
        self.assertEqual([row["text"] for row in history], originals)
        self.assertEqual([row["text"] for row in reference_window(rows)], originals[1:])

    def test_selected_reference_resolves_only_within_a_visible_user_event(self):
        rows = [{"event_id":"v","kind":"user_message","text":"一早铺纸。下午试光，天黑读数。"},
                {"event_id":"b","kind":"assistant_message","text":"知道了。"}]
        prompt=json.loads(reference_messages("这次试光呢？",rows,numbered=True)[1]["content"])
        self.assertEqual(prompt["previous"][0]["passages"][1:],["下午试光，","天黑读数。"])
        self.assertEqual(prompt["previous"][0]["whole"],[1,3])
        selection={"event_id":"v","first":2,"last":3,"label":2}
        def parse(item):
            return parse_reference({"matches":[item],"pick":1,"current_quote":""},rows,"这次试光呢？")
        output=parse(selection)
        self.assertEqual(output["references"],[{"event_id":"v","quote":"下午试光，天黑读数。"}])
        for change in ({"event_id":"b"},{"event_id":"other"},{"last":4},{"first":True},{"last":1}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                parse({**selection,**change})
