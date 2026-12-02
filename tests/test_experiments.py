import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from training.config import ROOT
from training.experiments import expand, execute


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = dict(configs={}, seeds=[7, 9], top_k=[8, 16], token_lambda=[0, 0.5])
        for name in ("train", "dev", "adapter_model.safetensors"):
            (self.root / name).write_text(name)
        for method in ("grpo", "opd", "hybrid", "tokenadv"):
            cfg = json.loads((ROOT / f"configs/alfworld_{method}.json").read_text())
            cfg.update(
                parent_checkpoint=str(self.root),
                teacher_checkpoint=str(self.root),
                train_data=str(self.root / "train"),
                dev_data=str(self.root / "dev"),
            )
            path = self.root / (method + ".json")
            path.write_text(json.dumps(cfg))
            self.spec["configs"][method] = str(path)
        self.output = self.root / "suite"

    def finish(self, command, **kwargs):
        cfg = json.loads(Path(command[command.index("--config") + 1]).read_text())
        run = Path(command[command.index("--run") + 1])
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.json").write_text(json.dumps(cfg))
        (run / "complete.json").write_text(
            json.dumps(dict(complete=True, steps=cfg["max_steps"]))
        )
        return SimpleNamespace(returncode=0)

    def test_grid_and_isolation(self):
        plan = expand(self.spec)
        self.assertEqual(len(plan["jobs"]), 14)
        self.assertEqual(len({j["id"] for j in plan["jobs"]}), 14)
        opd = next(j["config"] for j in plan["jobs"] if j["config"]["method"] == "opd")
        self.assertEqual(opd["learning_rate"], 5e-6)
        self.assertEqual(opd["batch_size"], 64)
        self.assertEqual({j["config"]["seed"] for j in plan["jobs"]}, {7, 9})

    def test_dry_run_no_executor(self):
        with patch("subprocess.run") as runner:
            execute(self.spec, self.output, dry_run=True, runner=runner)
            runner.assert_not_called()
        self.assertEqual(len(list((self.output / "configs").glob("*.json"))), 14)
        self.assertFalse((self.output / "runs").exists())

    def test_failure_stops_then_resume_skips_complete(self):
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return (
                SimpleNamespace(returncode=2)
                if len(calls) == 2
                else self.finish(command)
            )

        with self.assertRaises(RuntimeError):
            execute(self.spec, self.output, runner=runner)
        self.assertEqual(len(calls), 2)
        with patch("subprocess.run", side_effect=self.finish) as resumed:
            execute(self.spec, self.output, runner=resumed)
            self.assertEqual(resumed.call_count, 13)
            execute(self.spec, self.output, runner=resumed)
            self.assertEqual(resumed.call_count, 13)

    def test_zero_exit_without_completion_stops(self):
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            execute(
                self.spec,
                self.output,
                runner=lambda *a, **kw: SimpleNamespace(returncode=0),
            )

    def test_changed_assets_and_config_rejected(self):
        execute(self.spec, self.output, dry_run=True)
        (self.root / "train").write_text("changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            execute(self.spec, self.output, dry_run=True)

    def test_shared_data_and_seed_validation(self):
        path = Path(self.spec["configs"]["opd"])
        cfg = json.loads(path.read_text())
        cfg["train_data"] = str(self.root / "dev")
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "Shared"):
            expand(self.spec)
        self.spec["seeds"] = [7, 7]
        with self.assertRaisesRegex(ValueError, "Seeds"):
            expand(self.spec)

    def test_tampered_generated_config_and_completion(self):
        plan = execute(self.spec, self.output, dry_run=True)
        path = self.output / "configs" / (plan["jobs"][0]["id"] + ".json")
        original = path.read_text()
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Generated"):
            execute(self.spec, self.output, dry_run=True)
        path.write_text(original)
        execute(self.spec, self.output, runner=self.finish)
        complete = self.output / "runs" / plan["jobs"][0]["id"] / "complete.json"
        complete.write_text('{"complete":true,"steps":0}')
        with self.assertRaisesRegex(ValueError, "completion"):
            execute(self.spec, self.output, runner=self.finish)

    def test_interrupt_resumes_same_run(self):
        with self.assertRaises(KeyboardInterrupt):
            execute(
                self.spec,
                self.output,
                runner=lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()),
            )
        statuses = list((self.output / "status").glob("*.json"))
        self.assertEqual(json.loads(statuses[0].read_text())["status"], "interrupted")
        execute(self.spec, self.output, runner=self.finish)

    def test_real_cli_dry_run(self):
        spec = self.root / "spec.json"
        spec.write_text(json.dumps(self.spec))
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_experiments.py"),
                "--spec",
                str(spec),
                "--output",
                str(self.output),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout)["jobs"], 14)
        self.assertFalse((self.output / "runs").exists())
