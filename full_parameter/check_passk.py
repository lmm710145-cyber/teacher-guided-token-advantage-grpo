import unittest
from passk_state import Attempts, sampling_seed


class ProtocolTests(unittest.TestCase):
    def test_early_stop_denominators_and_resume(self):
        book = Attempts(3, 5)
        truth = {0: [True], 1: [False, False, True], 2: [False] * 5}
        seen = []
        while book.pending:
            i, a = book.pending.popleft()
            seen.append((i, a))
            book.finish({"task_index": i, "attempt": a, "success": truth[i][a - 1]})
        self.assertEqual(len(seen), 9)
        self.assertEqual(len(set(seen)), 9)
        self.assertEqual(book.metrics()["pass@1"], 1 / 3)
        self.assertEqual(book.metrics()["pass@5"], 2 / 3)
        self.assertFalse(Attempts(3, 5, book.records()).pending)
        with self.assertRaises(AssertionError):
            book.add({"task_index": 0, "attempt": 2, "success": False})

    def test_partial_resume(self):
        book = Attempts(2, 5, [{"task_index": 0, "attempt": 1, "success": False}])
        self.assertEqual(list(book.pending), [(0, 2), (1, 1)])

    def test_seeds(self):
        seeds = [
            sampling_seed("alfworld", "dev", "item", attempt, turn)
            for attempt in range(1, 6)
            for turn in range(50)
        ]
        self.assertEqual(len(set(seeds)), 250)
        self.assertEqual(seeds[0], sampling_seed("alfworld", "dev", "item", 1, 0))

    def test_quarter_schedule(self):
        n = 991
        cuts = [n * q // 4 for q in range(5)]
        seen = []
        steps = []
        for left, right in zip(cuts, cuts[1:]):
            count = 0
            for offset in range(left, right, 32):
                seen.extend(range(offset, min(offset + 32, right)))
                count += 1
            steps.append(count)
        self.assertEqual(steps, [8] * 4)
        self.assertEqual(seen, list(range(n)))


if __name__ == "__main__":
    unittest.main()
