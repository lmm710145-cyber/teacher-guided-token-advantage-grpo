import unittest
from grpo_group_filter import ValidGroupBatch


def group(i, rewards):
    return [
        {"group": i, "item_id": str(i), "attempt": a + 1, "reward": r}
        for a, r in enumerate(rewards)
    ]


class Tests(unittest.TestCase):
    def test_reject_constants_refill_fixed_batch(self):
        b = ValidGroupBatch()
        for i, rewards in enumerate([[1] * 8, [0] * 8, [0.5] * 8]):
            self.assertFalse(b.offer(group(i, rewards))["accepted"])
        self.assertEqual(b.missing, 4)
        with self.assertRaises(AssertionError):
            b.batch()
        for i in range(3, 7):
            self.assertTrue(b.offer(group(i, [0, 1] * 4))["accepted"])
        batch = b.batch()
        self.assertEqual(len(batch), 32)
        self.assertEqual({e["group"] for e in batch}, {3, 4, 5, 6})
        self.assertEqual(len(b.decisions), 7)

    def test_webshop_all_fail_can_be_valid(self):
        b = ValidGroupBatch(1)
        self.assertTrue(b.offer(group(0, [0.1, 0.2] * 4))["accepted"])
        self.assertEqual(len(b.batch()), 8)

    def test_group_size_and_unique_attempts(self):
        b = ValidGroupBatch()
        with self.assertRaises(AssertionError):
            b.offer(group(0, [0, 1]))
        x = group(0, [0, 1] * 4)
        x[-1]["attempt"] = 1
        with self.assertRaises(AssertionError):
            b.offer(x)


if __name__ == "__main__":
    unittest.main()
