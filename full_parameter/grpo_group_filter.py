"""Accept whole groups with unequal native rewards; never emit a partial batch."""

import math


class ValidGroupBatch:
    def __init__(self, groups=4, group_size=8):
        self.target = groups
        self.group_size = group_size
        self.accepted = []
        self.decisions = []
        self.seen = set()

    @property
    def missing(self):
        return self.target - len(self.accepted)

    def offer(self, episodes):
        assert self.missing > 0
        assert len(episodes) == self.group_size
        assert len({e["group"] for e in episodes}) == 1
        assert sorted(e["attempt"] for e in episodes) == list(
            range(1, self.group_size + 1)
        )
        assert len({e["item_id"] for e in episodes}) == 1
        item_id = episodes[0]["item_id"]
        assert item_id not in self.seen
        self.seen.add(item_id)
        rewards = [float(e["reward"]) for e in episodes]
        assert all(math.isfinite(r) for r in rewards)
        accepted = max(rewards) != min(rewards)
        decision = {
            "group": episodes[0]["group"],
            "item_id": item_id,
            "rewards": rewards,
            "accepted": accepted,
            "successes": sum(r >= 1 - 1e-8 for r in rewards),
            "reason": "nonconstant_native_reward"
            if accepted
            else "constant_native_reward",
        }
        self.decisions.append(decision)
        if accepted:
            self.accepted.append(episodes)
        return decision

    def batch(self):
        assert self.missing == 0, "Refuse an incomplete optimizer batch"
        result = [e for group in self.accepted for e in group]
        assert len(result) == self.target * self.group_size
        return result
