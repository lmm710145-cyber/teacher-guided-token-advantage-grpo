"""Exercise the real launcher and ledger with CPU stand-ins for GPU operations."""

import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import train_rl
from training import runtime as rt
from training.config import ROOT


class BudgetRunnerTests(unittest.TestCase):
    def run_training(self, root, limits=None, fail_eval_step=None, method="grpo"):
        config = json.loads((ROOT / f"configs/alfworld_{method}.json").read_text())
        parent = root / "parent"
        parent.mkdir(exist_ok=True)
        (parent / "adapter_model.safetensors").write_bytes(b"parent")
        config.update(
            max_steps=2,
            eval_steps=[0, 1, 2],
            batch_size=4,
            parent_checkpoint=str(parent),
            **(limits or {}),
        )
        config_file = root / "input.json"
        config_file.write_text(json.dumps(config))
        run = root / "run"
        run.mkdir(exist_ok=True)
        rt.write_json(run / "preflight.json", dict(passed=True, fingerprint="fixture"))
        calls = []

        class FakeWorker:
            def __init__(self, *args):
                pass

            def call(self, op, **kwargs):
                calls.append(op)
                if op == "collect":
                    episodes = [
                        dict(
                            item_id=str(i),
                            attempt=1,
                            advantage=1,
                            generated_tokens=1,
                            trace=[
                                dict(
                                    prompt_ids=[1],
                                    output_ids=[2],
                                    behavior_logprobs=[-0.1],
                                )
                            ],
                        )
                        for i in range(4)
                    ]
                    rt.write_json(
                        kwargs["output"],
                        dict(
                            complete=True,
                            budget_stop_reason=None,
                            seconds=2,
                            start_cursor=kwargs["cursor"],
                            cursor=kwargs["cursor"] + 4,
                            adapter_sha256=rt.digest(
                                Path(kwargs["adapter"]) / "adapter_model.safetensors"
                            ),
                            episodes=episodes,
                            candidate_episodes=episodes,
                            groups=[
                                dict(
                                    rewards=[0, 0, 1, 1],
                                    accepted=True,
                                    nonconstant=True,
                                )
                            ],
                        ),
                    )
                if op == "evaluate":
                    if kwargs["step"] == fail_eval_step:
                        raise RuntimeError("fixture evaluation interruption")
                    rt.write_json(Path(kwargs["output"]) / "summary.json", {})

            def close(self):
                pass

        class FakeOptimizer:
            def load_state_dict(self, state):
                pass

        class FakeTokenizer:
            def get_vocab(self):
                return {"a": 1}

            @property
            def backend_tokenizer(self):
                return self

            def to_str(self):
                return "fixture"

        def save(model, opt, path, state):
            path.mkdir(parents=True)
            (path / "adapter_model.safetensors").write_bytes(b"updated")
            rt.write_json(path / "state.json", state)
            torch.save(
                dict(
                    optimizer={},
                    rng=torch.get_rng_state(),
                    cuda_rng=[],
                    python_rng=random.getstate(),
                ),
                path / "training_state.pt",
            )
            rt.write_json(path / "complete.json", dict(complete=True))

        def freeze_advantages(model, fs, support, config, micro):
            from training.objectives import combine_advantages

            for f in fs:
                reward = torch.full((len(f["target_positions"]),), 0.8)
                baseline = torch.full_like(reward, 0.2)
                combined, local = combine_advantages(
                    torch.full_like(reward, f["advantage"]),
                    reward,
                    baseline,
                    config["token_lambda"],
                    mode=config["token_advantage_mode"],
                )
                f.update(
                    token_reward=reward,
                    token_baseline=baseline,
                    token_advantage=local,
                    combined_advantage=combined,
                    teacher_topk_mass=torch.ones_like(reward),
                    teacher_topk_hit=torch.ones_like(reward, dtype=torch.bool),
                )

        def update(model, opt, fs, refs, config, step, micro, **kwargs):
            if method == "tokenadv":
                calls.append(
                    ("update", kwargs["diagnostics"], config["token_advantage_mode"])
                )
            return dict(seconds=3, step=step)

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(
                patch(
                    "sys.argv",
                    [
                        "train_rl.py",
                        "train",
                        "--config",
                        str(config_file),
                        "--run",
                        str(run),
                    ],
                )
            )
            stack.enter_context(
                patch.object(train_rl, "fingerprint", return_value="fixture")
            )
            stack.enter_context(patch("training.worker.Worker", FakeWorker))
            stack.enter_context(
                patch(
                    "transformers.AutoTokenizer.from_pretrained",
                    return_value=FakeTokenizer(),
                )
            )
            stack.enter_context(patch.object(rt, "load_model", return_value=object()))
            stack.enter_context(
                patch.object(rt, "load_reference", return_value=object())
            )
            stack.enter_context(
                patch.object(rt, "optimizer", return_value=FakeOptimizer())
            )
            stack.enter_context(
                patch.object(
                    rt,
                    "score",
                    side_effect=lambda model, fs, micro: (
                        [torch.tensor([-0.1] * len(f["target_positions"])) for f in fs],
                        {"seconds": 0.001},
                    ),
                )
            )
            stack.enter_context(
                patch.object(rt, method + "_update", side_effect=update)
            )
            if method == "tokenadv":
                stack.enter_context(
                    patch.object(
                        rt, "score_topk", return_value=([], {"seconds": 0.001})
                    )
                )
                stack.enter_context(
                    patch.object(rt, "freeze_advantages", side_effect=freeze_advantages)
                )
            stack.enter_context(patch.object(rt, "save", side_effect=save))
            stack.enter_context(patch.object(rt, "audit", return_value={}))
            train_rl.main()
        return run, calls

    def test_exact_sampling_cap_allows_full_batch_update_then_stops(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, calls = self.run_training(root, dict(max_generated_tokens=4))
            budget = json.loads((run / "budget.json").read_text())
            self.assertEqual(budget["totals"]["effective_updates"], 1)
            self.assertEqual(budget["totals"]["generated_tokens"], 4)
            self.assertFalse((run / "complete.json").exists())
            self.assertEqual(
                json.loads((run / "status.json").read_text())["stage"],
                "budget_exhausted",
            )
            _, calls = self.run_training(root, dict(max_generated_tokens=4))
            self.assertEqual(calls, [])
            self.assertEqual(
                json.loads((run / "budget.json").read_text())["totals"],
                budget["totals"],
            )

    def test_checkpoint_resume_retains_cumulative_cost(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(RuntimeError, "evaluation interruption"):
                self.run_training(root, fail_eval_step=1)
            run, calls = self.run_training(root)
            self.assertEqual(calls.count("collect"), 1)
            complete = json.loads((run / "complete.json").read_text())
            self.assertEqual(complete["steps"], 2)
            self.assertEqual(complete["cumulative_usage"]["sampled_trajectories"], 8)
            self.assertEqual(complete["cumulative_usage"]["effective_updates"], 2)

    def test_teacher_budget_stops_before_scoring_without_claiming_update(self):
        with tempfile.TemporaryDirectory() as d:
            run, _ = self.run_training(
                Path(d), dict(max_teacher_tokens=3), method="opd"
            )
            budget = json.loads((run / "budget.json").read_text())
            self.assertEqual(budget["stop_reason"], "teacher_target_tokens")
            self.assertEqual(budget["totals"]["sampled_trajectories"], 4)
            self.assertEqual(budget["totals"].get("effective_updates", 0), 0)
            self.assertEqual(budget["totals"].get("teacher_target_tokens", 0), 0)

    def test_tokenadv_entrypoint_wires_switches_and_saves_signals(self):
        for enabled, gradients, mode in (
            (True, False, "centered"),
            (False, False, "reward_only"),
            (True, True, "trajectory_only"),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                run, calls = self.run_training(
                    Path(d),
                    dict(
                        tokenadv_diagnostics=enabled,
                        tokenadv_gradient_diagnostics=gradients,
                        token_advantage_mode=mode,
                    ),
                    method="tokenadv",
                )
                self.assertEqual(calls.count(("update", gradients, mode)), 2)
                files = list((run / "batches").rglob("token_advantages.pt"))
                self.assertEqual(len(files), 2)
                for path in files:
                    rows = torch.load(path, weights_only=True)
                    self.assertIn("teacher_topk_hit", rows[0])
                    self.assertIn("teacher_topk_mass", rows[0])
                    report = path.with_name("advantage_diagnostics.json")
                    self.assertEqual(report.exists(), enabled)
                    if enabled:
                        self.assertEqual(
                            json.loads(report.read_text())["token_advantage_mode"], mode
                        )


if __name__ == "__main__":
    unittest.main()
