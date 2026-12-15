import unittest

from memory_framework.evidence_review import expand_nomination_ranges, parse_rerank


class NominationRangeTests(unittest.TestCase):
    anchor = "先核实。只在阴天。后来修正。"
    sources = [{"id": "one", "text": "先交一批。中途受潮。箱底脱落。"}]
    common = {"id": "one", "role": "usable", "shared_action": "先核实", "unverified": []}

    def parse(self, row, task="transfer"):
        normalized = expand_nomination_ranges({"selections": [row]}, self.anchor, self.sources)
        return parse_rerank(normalized, "借做法", self.anchor, task, self.sources)["selections"][0]

    def test_closed_range_retains_middle_sentence_and_punctuation(self):
        row = {**self.common, "anchor_range": {"first": 1, "last": 3}, "candidate_range": {"first": 2, "last": 2}}
        self.assertEqual(self.parse(row)["anchor_quote"], self.anchor)
        self.assertEqual(self.parse(row)["quote"], "中途受潮。")
        self.assertEqual(self.parse({**row, "anchor_range": None}, "recall")["anchor_quote"], "")

    def test_malformed_ranges_and_legacy_gaps_never_become_new_evidence(self):
        row = {**self.common, "anchor_range": {"first": 1, "last": 2}, "candidate_range": {"first": 1, "last": 2}}
        for invalid in ([1, 3], {"first": 3, "last": 1}, {"first": 0, "last": 1}, {"first": 1, "last": 4},
                        {"first": True, "last": 2}, {"first": 1, "last": 10**15}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.parse({**row, "candidate_range": invalid})
        with self.assertRaises(ValueError):
            self.parse({**row, "anchor_span_ids": [1, 2]})
        classic = {**self.common, "anchor_span_ids": [1, 2], "candidate_span_ids": [1, 2, 3]}
        self.assertEqual(self.parse(classic)["quote"], self.sources[0]["text"])
        with self.assertRaises(ValueError):
            self.parse({**classic, "candidate_span_ids": [1, 3]})
