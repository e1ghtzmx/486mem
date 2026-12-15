"""Test the opt-in import boundary separately from retrieval and provenance."""
import unittest

from memory_framework import Scope
from memory_framework.evidence_review import archive_passages


class ArchivePassages(unittest.TestCase):
    def setUp(self):
        self.scope = Scope("test", "bot", "user", "archive")
        self.body = "值班的老师说｜这周先不换标签。"
        self.rows = [{"event_id": key, "kind": "user_message", "text": key + "|" + self.body}
                     for key in ("b", "a", "c")]
        self.headers = {(self.scope.key, key): key + "|" for key in ("a", "b", "c")}

    def project(self, **kwargs):
        return archive_passages(self.scope, self.rows, self.headers, **kwargs)

    def test_only_identical_registered_content_shares_a_review_slot(self):
        self.rows[0]["review_role"] = "counterexample"
        self.rows[2]["text"] += "但西区例外。"
        result = self.project()
        self.assertEqual([r["event_id"] for r in result], ["b", "c"])
        self.assertEqual(result[0]["text"], self.body)
        self.assertEqual(result[0]["review_role"], "counterexample")
        self.assertTrue(self.rows[0]["text"].startswith("b|"))
        self.assertTrue(result[1]["text"].endswith("但西区例外。"))

    def test_separate_speakers_ordinary_messages_and_explicit_lookups(self):
        self.rows[1]["kind"] = "assistant_message"
        self.headers.pop((self.scope.key, "c"))
        self.assertEqual([r["text"] for r in self.project()], [self.body, self.body, "c|" + self.body])
        self.assertEqual(self.project(lookup="a|"), self.rows)
        other = Scope("test", "bot", "another", "archive")
        self.assertEqual(archive_passages(other, self.rows, self.headers), self.rows)

    def test_mismatched_or_empty_payload_does_not_become_a_quote(self):
        for wrong in ("", "someone else|", self.rows[0]["text"]):
            self.headers[self.scope.key, "b"] = wrong
            with self.assertRaises(ValueError):
                self.project()
