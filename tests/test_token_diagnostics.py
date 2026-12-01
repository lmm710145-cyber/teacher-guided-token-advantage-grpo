"""Controlled objectives and diagnostic neutrality on CPU tensors."""

import contextlib
import unittest
from unittest.mock import patch

import torch

from training.config import ROOT, load
from training.objectives import (
    advantage_diagnostics,
    clipping_diagnostics,
    combine_advantages,
    clipped_objective,
)


def features(mode="centered", weight=0.5):
    result = []
    for i, advantage in enumerate((1.0, -1.0)):
        reward = torch.tensor([0.8, 0.0])
        baseline = torch.tensor([0.2, 0.2])
        combined, local = combine_advantages(
            torch.full_like(reward, advantage), reward, baseline, weight, mode=mode
        )
        result.append(
            dict(
                item_id=str(i),
                attempt=1,
                advantage=advantage,
                input_ids=[1, 2, 3],
                target_positions=[1, 2],
                trajectory_tokens=2,
                indices=[2 * i, 2 * i + 1],
                behavior_logprobs=[-0.1, -0.3] if i == 0 else [-0.7, -1.0],
                token_reward=reward,
                token_baseline=baseline,
                token_advantage=local,
                combined_advantage=combined,
                teacher_topk_mass=torch.tensor([0.9, 0.9]),
                teacher_topk_hit=torch.tensor([True, False]),
            )
        )
    return result


class TokenDiagnosticTests(unittest.TestCase):
    def config(self, **kwargs):
        return dict(load(ROOT / "configs/alfworld_tokenadv.json"), **kwargs)

    def test_modes_have_explicit_algebra_and_detached_signals(self):
        trajectory = torch.tensor([1.0, -1.0], requires_grad=True)
        reward = torch.tensor([0.8, 0.0], requires_grad=True)
        baseline = torch.tensor([0.2, 0.2], requires_grad=True)
        expected = {
            "centered": [1.3, -1.1],
            "reward_only": [1.4, -1.0],
            "trajectory_only": [1.0, -1.0],
        }
        for mode, values in expected.items():
            combined, local = combine_advantages(
                trajectory, reward, baseline, 0.5, mode=mode
            )
            torch.testing.assert_close(combined, torch.tensor(values))
            self.assertFalse(combined.requires_grad or local.requires_grad)
        with self.assertRaises(ValueError):
            combine_advantages(trajectory, reward, baseline, 0.5, mode="unknown")

    def test_trajectory_only_matches_lambda_zero_loss_and_gradient(self):
        g, r, b = (
            torch.tensor([1.0, -1.0]),
            torch.tensor([0.8, 0.0]),
            torch.tensor([0.2, 0.2]),
        )
        a, _ = combine_advantages(g, r, b, 4, mode="trajectory_only")
        zero, _ = combine_advantages(g, r, b, 0)
        lp = torch.tensor([-0.2, -0.7], requires_grad=True)
        old = torch.tensor([-0.5, -0.5])
        weights = torch.tensor([0.5, 0.5])
        left = clipped_objective(lp, old, old, a, weights)[0]
        right = clipped_objective(lp, old, old, zero, weights)[0]
        torch.testing.assert_close(left, right)
        torch.testing.assert_close(
            torch.autograd.grad(left, lp)[0], torch.autograd.grad(right, lp)[0]
        )

    def test_diagnostic_denominators_and_zero_groups(self):
        stats = advantage_diagnostics(features(), self.config())
        self.assertEqual(stats["diagnostic_tokens"], 4)
        self.assertEqual(stats["teacher_topk_hit_rate"], 0.5)
        self.assertEqual(stats["trajectory_local_sign_conflict_fraction"], 0.5)
        self.assertEqual(stats["nonzero_signal_sign_conflict_rate"], 0.5)
        self.assertEqual(stats["nonzero_trajectory_sign_flip_rate"], 0)
        rows = features()
        for f in rows:
            f["advantage"] = 0
            f["combined_advantage"] = 0.5 * f["token_advantage"]
        stats = advantage_diagnostics(rows, self.config())
        self.assertIsNone(stats["weighted_local_to_trajectory_rms"])
        self.assertIsNone(stats["nonzero_signal_sign_conflict_rate"])
        self.assertEqual(stats["zero_trajectory_advantage_token_fraction"], 1)

    def test_diagnostics_are_segment_invariant_and_do_not_touch_gradients(self):
        rows = features()
        split = []
        for f in rows:
            for i in range(2):
                split.append(
                    {k: v[i : i + 1] if torch.is_tensor(v) else v for k, v in f.items()}
                )
        self.assertEqual(
            advantage_diagnostics(rows, self.config()),
            advantage_diagnostics(split, self.config()),
        )
        rows[0]["token_reward"].requires_grad_()
        before = rows[0]["token_reward"].clone()
        advantage_diagnostics(rows, self.config())
        self.assertIsNone(rows[0]["token_reward"].grad)
        torch.testing.assert_close(before, rows[0]["token_reward"])

    def test_ratio_band_and_active_clipping_are_different(self):
        stats = clipping_diagnostics(
            torch.tensor([1.4, 0.6, 1.4, 0.6, 1.4]),
            torch.tensor([1.0, 1.0, -1.0, -1.0, 0.0]),
            torch.full((5,), 0.2),
            0.2,
        )
        self.assertAlmostEqual(stats["ratio_outside_clip_fraction"], 1.0)
        self.assertAlmostEqual(stats["active_policy_clip_fraction"], 0.4)

    def test_config_defaults_and_invalid_overrides(self):
        cfg = self.config()
        self.assertEqual(cfg["token_advantage_mode"], "centered")
        self.assertTrue(cfg["tokenadv_diagnostics"])
        self.assertFalse(cfg["tokenadv_gradient_diagnostics"])
        for override in (
            "token_advantage_mode=invalid",
            "tokenadv_diagnostics=1",
            'tokenadv_gradient_diagnostics="yes"',
        ):
            with self.assertRaises(ValueError):
                load(ROOT / "configs/alfworld_tokenadv.json", [override])
        with self.assertRaises(ValueError):
            load(
                ROOT / "configs/alfworld_grpo.json",
                ["token_advantage_mode=reward_only"],
            )

    def run_update(self, enabled, gradient_diagnostics=False, mode="centered"):
        from training import runtime as rt

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logps = torch.nn.Parameter(torch.tensor([-0.1, -0.3, -0.7, -1.0]))

            def cuda(self):
                return self

        model = Model()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        cfg = self.config(
            tokenadv_diagnostics=enabled, token_advantage_mode=mode, learning_rate=0.01
        )
        fs = features(mode)
        refs = [torch.tensor(f["behavior_logprobs"]) for f in fs]
        original_tensor, original_full = torch.tensor, torch.full

        def on_cpu(factory):
            def wrapped(*args, **kwargs):
                if kwargs.get("device") == "cuda":
                    kwargs["device"] = "cpu"
                return factory(*args, **kwargs)

            return wrapped

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self)
            )
            stack.enter_context(patch("torch.tensor", on_cpu(original_tensor)))
            stack.enter_context(patch("torch.full", on_cpu(original_full)))
            for name in ("reset_peak_memory_stats", "synchronize"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=None))
            for name in ("max_memory_allocated", "max_memory_reserved"):
                stack.enter_context(patch.object(torch.cuda, name, return_value=0))
            stack.enter_context(patch.object(rt, "release", return_value=None))
            stack.enter_context(
                patch.object(
                    rt,
                    "selected_logprobs",
                    side_effect=lambda m, rows, **kw: (
                        torch.cat([m.logps[f["indices"]] for f in rows]),
                        None,
                        None,
                    ),
                )
            )
            stats = rt.tokenadv_update(
                model, opt, fs, refs, cfg, 1, 1, diagnostics=gradient_diagnostics
            )
        return model.logps.detach(), stats

    def test_diagnostic_switches_preserve_actual_optimizer_update(self):
        disabled, plain = self.run_update(False)
        enabled, summary = self.run_update(True)
        gradients, detailed = self.run_update(True, True)
        torch.testing.assert_close(disabled, enabled, rtol=0, atol=0)
        torch.testing.assert_close(disabled, gradients, rtol=0, atol=0)
        self.assertNotIn("teacher_topk_hit_rate", plain)
        self.assertIn("active_policy_clip_fraction", summary)
        self.assertIn("unclipped_gradient_cosine", detailed)

    def test_ablation_modes_reach_optimizer(self):
        centered, _ = self.run_update(True)
        reward, _ = self.run_update(True, mode="reward_only")
        trajectory, stats = self.run_update(True, mode="trajectory_only")
        self.assertFalse(torch.equal(centered, reward))
        self.assertFalse(torch.equal(centered, trajectory))
        self.assertEqual(stats["local_rms"], 0)


if __name__ == "__main__":
    unittest.main()
