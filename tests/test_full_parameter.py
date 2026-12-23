"""CPU checks for the standalone full-parameter experiments."""

import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1] / "full_parameter"


def module(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class FullParameterTests(unittest.TestCase):
    def test_search_and_demonstrations_use_the_same_permutation(self):
        ws = module("webshop_search.py")
        prefix = ["Shop", "Page 1 (Total results: 4)", "Next >"]
        blocks = [[f"B{i:09d}", f"item {i}", f"${i}.00"] for i in range(4)]
        page = ws.SEP.join(prefix + sum(blocks, []))
        reversed_page = ws.SEP.join(prefix + sum(blocks[::-1], []))
        action = "The first product fits.\nclick[B000000000]"
        row = {
            "item_id": "demo",
            "messages": [
                {"role": "user", "content": page},
                {"role": "assistant", "content": action},
            ],
        }
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ws.settings()["mode"], "shuffled")
            shuffled = ws.shuffle_page(page, "demo")
            self.assertEqual(shuffled, ws.shuffle_page(reversed_page, "demo"))
            p, items, number = ws.parse_page(shuffled)
            self.assertEqual((p, number), (prefix, 1))
            self.assertCountEqual(items, blocks)
            demo = ws.transform(row)["messages"]
            self.assertEqual(demo[0]["content"], shuffled)
            ordinal = ws.WORDS[items.index(blocks[0])]
            self.assertEqual(demo[1]["content"], action.replace("first", ordinal))
            self.assertEqual(row["messages"][0]["content"], page)
            self.assertEqual(row["messages"][1]["content"], action)
            os.environ["WEBSHOP_SEARCH_ORDER"] = "original"
            self.assertEqual(ws.transform(row), row)

    def test_top_k_keeps_full_vocabulary_normalizer(self):
        support = module("mixed8-20261216/token_support.py")
        teacher = torch.tensor([[0.5, 0.3, 0.2]]).log().repeat(2, 1)
        student = torch.tensor([[0.2, 0.3, 0.5]]).log().repeat(2, 1)
        ids, prob, reward, hit = support.teacher_support(
            teacher, torch.tensor([1, 2]), 2
        )
        self.assertEqual(hit.tolist(), [True, False])
        torch.testing.assert_close(reward, torch.tensor([0.3, 0.0]))
        torch.testing.assert_close(prob.sum(1), torch.full((2,), 0.8))
        baseline = support.student_baseline(student, ids, prob)
        torch.testing.assert_close(baseline, torch.full((2,), 0.19))

    def test_coverage(self):
        plan = module("prepare_ablation.py")
        schedule = module("grpo_traversal.py")
        self.assertEqual(
            set(plan.PAIRS.values()), {(1, 0), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75)}
        )
        for env, n, steps in [("webshop", 2311, 578), ("alfworld", 757, 190)]:
            c = json.loads((ROOT / f"{env}.json").read_text())
            self.assertEqual((c["train_tasks"], c["expected_updates"]), (n, steps))
            self.assertEqual((c["teacher_top_k"], c["group_size"]), (64, 8))
            self.assertEqual(c["expected_trajectories"], n * 8)
            tasks = list(range(n))
            order = schedule.ordered_tasks(tasks, c["seed"])
            self.assertEqual(order, schedule.ordered_tasks(tasks, c["seed"]))
            self.assertEqual(sorted(order), list(range(n)))
            self.assertEqual(len(range(0, n, c["tasks_per_update"])), steps)
