"""Budget arithmetic and persistence do not require CUDA or model downloads."""

import json
import tempfile
import unittest
from pathlib import Path

from training.budgets import BudgetLedger, collection_usage, teacher_usage
from training.config import ROOT, load


def batch():
    accepted = [dict(generated_tokens=3), dict(generated_tokens=5)]
    return dict(
        episodes=accepted,
        candidate_episodes=accepted + [dict(generated_tokens=7)],
        groups=[
            dict(rewards=[1, 0], accepted=True, nonconstant=True),
            dict(rewards=[0, 0], accepted=False, nonconstant=False),
        ],
        seconds=2.5,
    )


class BudgetTests(unittest.TestCase):
    def test_discarded_rollouts_are_charged(self):
        result = collection_usage(batch())
        self.assertEqual(result["generated_tokens"], 15)
        self.assertEqual(result["accepted_generated_tokens"], 8)
        self.assertEqual(result["discarded_generated_tokens"], 7)
        self.assertEqual(result["sampled_trajectories"], 3)
        self.assertEqual(result["zero_variance_groups"], 1)
        self.assertEqual(result["candidate_groups"], 2)
        self.assertEqual(result["accepted_groups"], 1)

    def test_singletons_are_not_grpo_zero_variance_groups(self):
        b = batch()
        b["groups"] = [dict(rewards=[0], accepted=True, nonconstant=False)]
        usage = collection_usage(b)
        self.assertEqual(usage["zero_variance_groups"], 0)
        self.assertEqual(usage["singleton_groups"], 1)

    def test_teacher_tokens_all_methods(self):
        fs = [
            dict(input_ids=[1, 2, 3], target_positions=[1, 2]),
            dict(input_ids=[4, 5], target_positions=[1]),
        ]
        self.assertEqual(teacher_usage(fs, "grpo")["teacher_target_tokens"], 0)
        for method in ("opd", "hybrid", "tokenadv"):
            self.assertEqual(
                teacher_usage(fs, method),
                dict(teacher_target_tokens=3, teacher_input_tokens=5),
            )

    def test_resume_does_not_double_charge_cached_batch(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            cfg = dict(max_generated_tokens=20, max_sampled_trajectories=4)
            ledger = BudgetLedger(path, cfg, "identity")
            ledger.begin("collect:1")
            ledger.finish("collect:1", collection_usage(batch()))
            resumed = BudgetLedger(path, cfg, "identity")
            resumed.finish("collect:1", collection_usage(batch()))
            self.assertEqual(resumed.remaining()["generated_tokens"], 5)
            self.assertEqual(resumed.remaining()["sampled_trajectories"], 1)
            resumed.begin("score:1:0")
            resumed.finish(
                "score:1:0", dict(teacher_target_tokens=8, training_seconds=1)
            )
            self.assertEqual(resumed.totals()["training_seconds"], 3.5)
            with self.assertRaises(ValueError):
                resumed.finish("collect:1", dict(generated_tokens=99))
            with self.assertRaises(ValueError):
                BudgetLedger(path, cfg, "changed")

    def test_pending_phase_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            ledger = BudgetLedger(path, {}, "identity")
            ledger.begin("score:1:0")
            with self.assertRaisesRegex(ValueError, "unknown cost"):
                BudgetLedger(path, {}, "identity").recover(d)

    def test_recover_durable_collection_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "batches/update-1"
            folder.mkdir(parents=True)
            ledger = BudgetLedger(root / "budget.json", {}, "identity")
            ledger.begin("collect:1")
            (folder / "batch.json").write_text(
                json.dumps(dict(batch(), complete=False))
            )
            ledger.recover(root)
            self.assertEqual(ledger.totals()["generated_tokens"], 15)
            ledger.begin("update:1")
            (folder / "update.json").write_text(json.dumps(dict(seconds=3)))
            checkpoint = root / "checkpoints/step-1"
            checkpoint.mkdir(parents=True)
            (checkpoint / "complete.json").write_text("{}")
            ledger.recover(root)
            self.assertEqual(ledger.totals()["effective_updates"], 1)
            self.assertEqual(ledger.totals()["training_seconds"], 5.5)

    def test_limits_validation_and_stop_persistence(self):
        for value in ('"x"', "-1", "0", "true", "1.5", "NaN"):
            with self.assertRaises(ValueError):
                load(
                    ROOT / "configs/alfworld_grpo.json",
                    ["max_generated_tokens=" + value],
                )
        cfg = load(ROOT / "configs/alfworld_grpo.json", ["max_generated_tokens=10"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            ledger = BudgetLedger(path, cfg, "identity")
            ledger.finish("collect:1", dict(generated_tokens=10))
            self.assertEqual(ledger.exhausted(), "generated_tokens")
            ledger.stop("generated_tokens")
            self.assertEqual(
                BudgetLedger(path, cfg, "identity").data["stop_reason"],
                "generated_tokens",
            )


class SamplerBudgetTests(unittest.TestCase):
    def sampler(self, root, method):
        from scripts.sampler import Sampler

        sampler = Sampler.__new__(Sampler)
        sampler.c = load(ROOT / f"configs/alfworld_{method}.json")
        sampler.c.update(
            batch_size=4,
            max_concurrent_trajectories=4,
            max_candidate_groups_per_update=8,
        )
        sampler.train = [dict(item_id=str(i), environment_index=i) for i in range(10)]
        sampler.run = root
        sampler.activate = lambda *args: None
        (root / "adapter_model.safetensors").write_bytes(b"fixture")

        def episodes(jobs, step):
            return [
                dict(
                    item_id=t["item_id"],
                    attempt=a,
                    initial_observation="same",
                    reward=0,
                    trace=[{}],
                    generated_tokens=3,
                )
                for t, a in jobs
            ]

        sampler.episodes = episodes
        return sampler

    def request(self, root, remaining):
        return dict(
            adapter=str(root),
            version=1,
            step=1,
            cursor=0,
            output=str(root / "batch.json"),
            remaining_budget=remaining,
        )

    def test_grpo_filtered_groups_count_toward_global_cap(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sampler = self.sampler(root, "grpo")
            sampler.collect(self.request(root, dict(sampled_trajectories=5)))
            b = json.loads((root / "batch.json").read_text())
            self.assertFalse(b["complete"])
            self.assertEqual(b["budget_stop_reason"], "sampled_trajectories")
            self.assertEqual(b["usage"]["sampled_trajectories"], 4)
            self.assertEqual(b["usage"]["generated_tokens"], 12)
            self.assertEqual(b["usage"]["accepted_groups"], 0)

    def test_token_budget_checked_between_complete_waves(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sampler = self.sampler(root, "grpo")
            sampler.collect(self.request(root, dict(generated_tokens=1)))
            b = json.loads((root / "batch.json").read_text())
            self.assertEqual(b["budget_stop_reason"], "generated_tokens")
            self.assertEqual(b["usage"]["generated_tokens"], 12)
            self.assertFalse(b["complete"])

    def test_teacher_methods_accept_constant_groups_with_exact_trajectory_cap(self):
        for method in ("opd", "hybrid", "tokenadv"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                sampler = self.sampler(root, method)
                sampler.collect(self.request(root, dict(sampled_trajectories=4)))
                b = json.loads((root / "batch.json").read_text())
                self.assertTrue(b["complete"])
                self.assertEqual(b["usage"]["sampled_trajectories"], 4)
                self.assertEqual(b["usage"]["generated_tokens"], 12)

    def test_no_partial_group_when_remaining_budget_is_too_small(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sampler = self.sampler(root, "tokenadv")
            sampler.collect(self.request(root, dict(sampled_trajectories=3)))
            b = json.loads((root / "batch.json").read_text())
            self.assertEqual(b["usage"]["sampled_trajectories"], 0)
            self.assertFalse(b["complete"])


if __name__ == "__main__":
    unittest.main()
