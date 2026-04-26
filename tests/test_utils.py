import asyncio
import unittest
from util import handle_column_name_collision, batched_apply, concurrent_abatched_apply

# TODO run tests during every build


class HandleColumnNameCollisionTest(unittest.TestCase):
    def test_no_collision(self):
        self.assertEqual(
            handle_column_name_collision(["column1", "column2"], "column3"), "column3"
        )

    def test_direct_collision(self):
        self.assertEqual(
            handle_column_name_collision(["column1", "column2"], "column1"),
            "column1 (#1)",
        )

    def test_incremental_collision(self):
        self.assertEqual(
            handle_column_name_collision(["column", "column (#1)"], "column"),
            "column (#2)",
        )

    def test_multiple_collision(self):
        self.assertEqual(
            handle_column_name_collision(
                ["column", "column (#1)", "column (#2)"], "column"
            ),
            "column (#3)",
        )

    def test_collision_with_mixed_numbers(self):
        self.assertEqual(
            handle_column_name_collision(["column", "column (#2)"], "column"),
            "column (#1)",
        )

    def test_collision_with_whitespace(self):
        self.assertEqual(
            handle_column_name_collision(["column", "column (#2)"], "column "),
            "column (#1)",
        )

    def test_collision_with_whitespace_and_index(self):
        self.assertEqual(
            handle_column_name_collision(["column", "column (#2)"], "column  (#1)"),
            "column  (#1)",
        )


class BatchedApplyTest(unittest.TestCase):
    def test_single_batch(self):
        result = batched_apply(lambda x: [v * 2 for v in x], [1, 2, 3], batch_size=10)
        self.assertEqual(result, [2, 4, 6])

    def test_multiple_batches(self):
        calls = []
        def fn(batch):
            calls.append(len(batch))
            return batch
        result = batched_apply(fn, list(range(10)), batch_size=3)
        self.assertEqual(result, list(range(10)))
        self.assertEqual(calls, [3, 3, 3, 1])

    def test_empty_input(self):
        self.assertEqual(batched_apply(lambda x: x, [], batch_size=5), [])

    def test_exact_batch_boundary(self):
        calls = []
        def fn(batch):
            calls.append(len(batch))
            return batch
        batched_apply(fn, list(range(6)), batch_size=3)
        self.assertEqual(calls, [3, 3])


class ConcurrentAbatchedApplyTest(unittest.TestCase):
    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_results_are_complete_and_ordered(self):
        async def afn(batch):
            return [v * 2 for v in batch]

        result = self._run(
            concurrent_abatched_apply(afn, list(range(10)), batch_size=3, max_concurrent=2)
        )
        self.assertEqual(result, [v * 2 for v in range(10)])

    def test_splits_into_correct_batch_sizes(self):
        call_sizes = []

        async def afn(batch):
            call_sizes.append(len(batch))
            return batch

        self._run(concurrent_abatched_apply(afn, list(range(10)), batch_size=3, max_concurrent=4))
        self.assertEqual(sorted(call_sizes), [1, 3, 3, 3])

    def test_concurrency_limit_is_respected(self):
        import asyncio as _asyncio

        active = [0]
        peak = [0]

        async def afn(batch):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            await _asyncio.sleep(0)
            active[0] -= 1
            return batch

        self._run(
            concurrent_abatched_apply(afn, list(range(9)), batch_size=3, max_concurrent=2)
        )
        self.assertLessEqual(peak[0], 2)

    def test_empty_input(self):
        async def afn(batch):
            return batch

        result = self._run(concurrent_abatched_apply(afn, [], batch_size=5, max_concurrent=2))
        self.assertEqual(result, [])

    def test_max_concurrent_above_batch_count(self):
        async def afn(batch):
            return [v + 1 for v in batch]

        result = self._run(
            concurrent_abatched_apply(afn, [1, 2, 3], batch_size=10, max_concurrent=100)
        )
        self.assertEqual(result, [2, 3, 4])
