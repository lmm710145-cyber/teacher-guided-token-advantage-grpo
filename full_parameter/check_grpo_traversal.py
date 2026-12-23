import contextlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import grpo_collect_traversal as collect
from grpo_traversal import ordered_tasks, task_at, continuation_lr, next_boundary


class TraversalTests(unittest.TestCase):
    def test_schedule_and_coverage_order(self):
        tasks = [{"item_id": str(i)} for i in range(31)]
        self.assertEqual(
            [task_at(tasks, 42, i) for i in range(31)], ordered_tasks(tasks, 42)
        )
        self.assertEqual(
            [task_at(tasks, 42, i) for i in range(31, 62)], ordered_tasks(tasks, 42, 1)
        )
        self.assertEqual(next_boundary(114, 114, 2311, 128), 242)
        self.assertEqual(next_boundary(114, 242, 2311, 128), 370)
        c = {
            "warmup_steps": 3,
            "learning_rate": 1e-6,
            "start_cursor": 114,
            "train_tasks": 2311,
        }
        self.assertAlmostEqual(continuation_lr(c, 1, 118), 1e-6 / 3)
        self.assertAlmostEqual(continuation_lr(c, 3, 130), 1e-6)
        self.assertAlmostEqual(continuation_lr(c, 400, 2311), 1e-7)
        self.assertAlmostEqual(continuation_lr(c, 401, 2318), 1e-7)

    def test_boundary_carry_full_batches_and_tail_refill(self):
        tasks = [{"item_id": str(i)} for i in range(31)]
        order = ordered_tasks(tasks, 42)
        cursor = 7
        boundary = 13
        pending = []
        seen = []
        updates = []
        carried = False
        tail = False

        def fake_wave(c, jobs, out, step, engine, tok):
            return [
                {
                    "group": j["group"],
                    "item_id": j["task"]["item_id"],
                    "attempt": j["attempt"],
                    "reward": float(j["attempt"] % 2) if j["group"] % 5 else 1.0,
                    "trace": [],
                    "success": bool(j["attempt"] % 2),
                }
                for j in jobs
            ]

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            data = root / "data" / "webshop"
            data.mkdir(parents=True)
            (data / "rl_train.jsonl").write_text(
                "".join(json.dumps(x) + "\n" for x in tasks)
            )
            c = {
                "env": "webshop",
                "size": "1.7B",
                "groups_per_update": 4,
                "group_size": 8,
                "seed": 42,
                "max_candidate_groups_per_update": 256,
                "max_collection_seconds": 7200,
            }
            config = root / "config.json"
            config.write_text(json.dumps(c))
            stack.enter_context(patch.object(collect, "DATA", root / "data"))
            stack.enter_context(patch.object(collect, "tokenizer", lambda size: None))
            stack.enter_context(patch.object(collect, "rollout_wave", fake_wave))
            stack.enter_context(
                patch.dict(
                    sys.modules, {"vllm": types.SimpleNamespace(LLM=lambda **kw: None)}
                )
            )
            count = 0
            while cursor < 31 or pending:
                if cursor == boundary and boundary < 31:
                    carried |= bool(pending)
                    boundary = min(31, boundary + 5)
                stop = boundary if cursor < 31 else 287
                path = root / "pending.json"
                path.write_text(json.dumps(pending))
                out = root / f"out{count}"
                args = [
                    "collect",
                    "--config",
                    str(config),
                    "--checkpoint",
                    "unchanged-policy",
                    "--out",
                    str(out),
                    "--pending",
                    str(path),
                    "--step",
                    str(len(updates) + 1),
                    "--cursor",
                    str(cursor),
                    "--stop-cursor",
                    str(stop),
                ]
                with patch.object(sys, "argv", args):
                    collect.main()
                result = json.loads((out / "summary.json").read_text())
                pending = json.loads((out / "episodes.json").read_text())
                self.assertLessEqual(result["cursor_end"], stop)
                seen.extend(
                    g["item_id"] for g in result["groups"] if not g["tail_refill"]
                )
                tail |= any(g["tail_refill"] for g in result["groups"])
                self.assertFalse(
                    {g["item_id"] for g in result["groups"] if not g["accepted"]}
                    & {e["item_id"] for e in pending}
                )
                if result["batch_complete"]:
                    self.assertEqual(len(pending), 32)
                    self.assertEqual(len({e["item_id"] for e in pending}), 4)
                    updates.append(pending)
                    pending = []
                else:
                    self.assertEqual(result["cursor_end"], stop)
                cursor = result["cursor_end"]
                count += 1
                self.assertLess(count, 40)
            self.assertEqual(seen, [t["item_id"] for t in order[7:]])
            self.assertTrue(carried)
            self.assertTrue(tail)
            self.assertTrue(updates)


if __name__ == "__main__":
    unittest.main()
