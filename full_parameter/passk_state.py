"""Sequential attempts: pass@1 is the first draw, pass@k is any success by k."""

import hashlib
from collections import deque


def sampling_seed(env, split, item_id, attempt, turn):
    payload = f"42|{env}|{split}|{item_id}|{attempt}|{turn}"
    return (
        int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")
        & 0x7FFFFFFF
    )


class Attempts:
    def __init__(self, n, k, records=()):
        assert n > 0 and k >= 1
        self.n, self.k = n, k
        self.by_task = [[] for _ in range(n)]
        for record in records:
            self.add(record)
        self.pending = deque(
            (i, len(rows) + 1)
            for i, rows in enumerate(self.by_task)
            if not self.done(i)
        )

    def done(self, i):
        rows = self.by_task[i]
        return any(r["success"] for r in rows) or len(rows) == self.k

    def add(self, record):
        i = record["task_index"]
        rows = self.by_task[i]
        assert not self.done(i) and record["attempt"] == len(rows) + 1
        rows.append(record)

    def finish(self, record):
        self.add(record)
        if not self.done(record["task_index"]):
            self.pending.append((record["task_index"], record["attempt"] + 1))

    def records(self):
        return [r for rows in self.by_task for r in rows]

    def metrics(self):
        counts = {
            f"pass@{k}": sum(
                any(r["success"] for r in rows[:k]) for rows in self.by_task
            )
            for k in range(1, self.k + 1)
        }
        return {
            "tasks": self.n,
            "completed": sum(self.done(i) for i in range(self.n)),
            "first_attempts_completed": sum(bool(rows) for rows in self.by_task),
            "attempts_executed": sum(map(len, self.by_task)),
            "success_counts": counts,
            **{key: value / self.n for key, value in counts.items()},
        }
