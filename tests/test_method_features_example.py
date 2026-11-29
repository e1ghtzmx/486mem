import json
import unittest

from examples.method_features import (
    extraction_messages,
    glossary_messages,
    mapping_messages,
    parse_extraction,
    parse_glossary,
    parse_mapping,
)


class MethodFeaturesExampleTest(unittest.TestCase):
    def setUp(self):
        self.text = "我把每次测量写在独立小纸上，最后按日放进记录夹。"
        self.features = [
            {"method": "逐次单独记录观测", "quote": "把每次测量写在独立小纸上", "weight": 5},
            {"method": "按日归档", "quote": "按日放进记录夹", "weight": 3},
        ]
        self.glossary = parse_glossary({
            "dimensions": [
                {"name": "逐次记录", "definition": "每次观察分别写下一条记录"},
                {"name": "按日归档", "definition": "按时间中的日期整理旧记录"},
            ],
        })

    def test_extraction_requires_evidence_from_the_single_source(self):
        self.assertEqual(json.loads(extraction_messages(self.text)[1]["content"]), {"text": self.text})
        self.assertEqual(parse_extraction({"features": self.features}, self.text), self.features)
        self.assertEqual(parse_extraction({"features": []}, self.text), [])
        for bad in ({"quote": "先写结论"}, {"weight": True}, {"weight": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_extraction({"features": [{**self.features[0], **bad}]}, self.text)

    def test_glossary_sees_only_archive_action_phrases_and_issues_stable_ids(self):
        archive = [self.features, [self.features[0]]]
        data = json.loads(glossary_messages(archive)[1]["content"])
        self.assertEqual(data, {"archive_actions": sorted(row["method"] for row in self.features)})
        self.assertEqual([row["id"] for row in self.glossary], ["d001", "d002"])
        with self.assertRaises(ValueError):
            parse_glossary({"dimensions": [{"name": "记录", "definition": "写下"}] * 2})

    def test_mapping_preserves_source_and_rejects_invented_or_repeated_dimensions(self):
        data = json.loads(mapping_messages(self.features, self.glossary)[1]["content"])
        self.assertEqual(data["glossary"], self.glossary)
        self.assertEqual(data["features"][1]["feature_index"], 2)
        self.assertEqual(parse_mapping({"matches": []}, self.features, self.glossary), [])
        first_match = {"feature_index": 1, "dimension": "d001"}
        self.assertEqual(
            parse_mapping({"matches": [first_match]}, self.features, self.glossary),
            [{"id": "d001", "feature_index": 1, **self.features[0]}],
        )
        for bad in ({"feature_index": 2, "dimension": "d001"},
                    {"feature_index": 1, "dimension": "d002"},
                    {"feature_index": 2, "dimension": "d003"},
                    {"feature_index": 3, "dimension": "d002"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_mapping({"matches": [first_match, bad]}, self.features, self.glossary)
