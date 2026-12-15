import asyncio
import unittest
from unittest.mock import AsyncMock

from memory_framework.counterexample import parse_failure_fit, supplement_counterexample


class FailureFitTests(unittest.TestCase):
    def test_matching_function_requires_a_verbatim_excerpt_from_each_separate_source(self):
        anchor = "用替身演练一次再开场。"
        source = "预演时只用了空台。现场挂上幕布后挡住了出入口。"
        match = {"fit": "same_function", "target": "提前发现正式现场的问题", "observed_problem": "预演未包含幕布",
                 "anchor_quote": "用替身演练一次", "source_quote": "预演时只用了空台"}
        self.assertTrue(parse_failure_fit(match, anchor, source))
        for verdict in ("separate", "unclear"):
            self.assertFalse(parse_failure_fit({**match, "fit": verdict}, anchor, source))
        for change in ({"source_quote": ""}, {"anchor_quote": "预演时只用了空台"}, {"fit": "similar"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_failure_fit({**match, **change}, anchor, source)


class SupplementCounterexampleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.row = {"event_id": "trial", "text": "用纸箱试贴标签。运输时标签滑掉。"}
        self.other = {"event_id": "other", "text": "把标签换成蓝色。运输时标签卷边。"}
        self.failure = {"event_id": "trial", "role": "counterexample", "outcome": "failure",
                        "text": "用纸箱试贴标签", "outcome_quote": "运输时标签滑掉"}
        self.success = {"event_id": "success", "role": "usable", "outcome": "success"}

    async def test_independent_boundary_still_requires_literal_attempt_and_failure(self):
        review = AsyncMock(return_value=[self.failure])
        self.assertEqual(await supplement_counterexample([self.row], [], review, independent=True), [self.failure])
        review.return_value = [{**self.failure,"outcome_quote":"未发生的结果"}]
        with self.assertRaises(ValueError):
            await supplement_counterexample([self.row], [], review, independent=True)

    async def test_first_ranked_failure_can_be_added_without_displacing_three_successes(self):
        approved = [{**self.success, "event_id": key} for key in ("one", "two", "three")]
        rows = [self.row, {"event_id": "three", "text": "三"}, self.other,
                {"event_id": "one", "text": "一"}, {"event_id": "two", "text": "二"}]
        review = AsyncMock(return_value=[self.failure])
        result = await supplement_counterexample(rows, approved, review)
        review.assert_awaited_once_with([self.row, self.other])
        self.assertEqual([r["event_id"] for r in result], ["one", "two", "three", "trial"])
        self.assertEqual(result[-1], self.failure)
        self.assertEqual([r["event_id"] for r in approved], ["one", "two", "three"])

    async def test_only_a_missing_counterexample_after_success_triggers_review(self):
        for approvals, rows in (
            ([], [self.row]),
            ([self.failure], [self.other]),
            ([self.success, self.failure], [self.other]),
            ([self.success], [{"event_id": "success", "text": "已审过的源"}]),
        ):
            with self.subTest(approvals=approvals, rows=rows):
                review = AsyncMock()
                self.assertEqual(await supplement_counterexample(rows, approvals, review), approvals)
                review.assert_not_awaited()
        review = AsyncMock(return_value=[])
        self.assertEqual(await supplement_counterexample([self.row], [self.success], review), [self.success])
        review.assert_awaited_once_with([self.row])

    async def test_excerpts_and_outcome_must_belong_to_one_unapproved_source(self):
        for changes in (
            {"event_id": "not-retrieved"},
            {"event_id": "success"},
            {"text": "把标签换成蓝色"},
            {"outcome_quote": "运输时标签卷边"},
            {"outcome_quote": "   "},
            {"outcome": "unknown"},
            {"role": "usable"},
        ):
            with self.subTest(changes=changes):
                review = AsyncMock(return_value=[{**self.failure, **changes}])
                # Even matching words do not authorize another use of an approved source.
                already_used = {**self.row, "event_id": "success"}
                with self.assertRaises(ValueError):
                    await supplement_counterexample([self.row, self.other, already_used], [self.success], review)

    async def test_a_review_cannot_append_two_failures(self):
        second = {**self.failure, "event_id": "other", "text": "把标签换成蓝色", "outcome_quote": "运输时标签卷边"}
        with self.assertRaises(ValueError):
            await supplement_counterexample([self.row, self.other], [self.success],
                                            AsyncMock(return_value=[self.failure, second]))

    async def test_provider_error_is_visible_to_the_host(self):
        with self.assertRaisesRegex(TimeoutError, "provider timeout"):
            await supplement_counterexample([self.row], [self.success],
                                            AsyncMock(side_effect=TimeoutError("provider timeout")))

    async def test_cancelling_turn_cancels_the_supplement(self):
        started = asyncio.Event()
        finished = asyncio.Event()

        async def blocked_review(rows):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()

        task = asyncio.create_task(supplement_counterexample([self.row], [self.success], blocked_review))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(finished.is_set())
