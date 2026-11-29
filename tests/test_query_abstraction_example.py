import json
import unittest

from examples.query_abstraction import abstraction_messages, parse_abstraction


class QueryAbstractionTest(unittest.TestCase):
    def test_prompt_exposes_only_one_anchor_and_its_query(self):
        context = "我先做了样品，观察使用结果后调整。"
        terms = ["先做了样品", "观察使用结果"]
        data = json.loads(abstraction_messages("类似方法呢", context, terms)[1]["content"])
        self.assertEqual(data, {"question": "类似方法呢", "context": context, "concrete_terms": terms})
        result = {"query": "先少量尝试，观察使用效果再调整。", "quotes": ["先做了样品，观察使用结果后调整"]}
        self.assertEqual(parse_abstraction(result, "", context, terms), result)

    def test_quotes_cannot_import_conditions_from_another_event(self):
        context = "我先做了样品，观察使用结果后调整。"
        for quotes in ([], ["温度与正式使用相同"], ["先做了样品"] * 2):
            with self.subTest(quotes=quotes), self.assertRaises(ValueError):
                parse_abstraction({"query": "先小试", "quotes": quotes}, "", context, [])
