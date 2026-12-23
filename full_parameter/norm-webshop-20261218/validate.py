import sys, json, torch, unittest, math, hashlib, random, collections
from pathlib import Path

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
from core import *
from common import DATA, read, sha
from grpo_traversal import ordered_tasks
from types import SimpleNamespace


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(96, 12)
        self.lm_head = torch.nn.Linear(12, 96, bias=False)

    def model(self, input_ids, attention_mask, use_cache):
        return SimpleNamespace(
            last_hidden_state=self.embed(
                input_ids.masked_fill(~attention_mask.bool(), 0)
            )
        )


def cfg(n):
    return json.loads((out / n / "config.json").read_text())


jobs = json.loads((out / "plan.json").read_text())["jobs"]


class Test(unittest.TestCase):
    def test_hybrid(self):
        x = torch.tensor([-0.4, -0.6], requires_grad=True)
        old = x.detach().clone()
        ref = old - 0.15
        t = torch.tensor([-0.2, -0.8], requires_grad=True)
        a = torch.tensor([1.0, -1.0])
        loss, rl, opd, k, _ = objective(
            x,
            old,
            ref,
            a,
            torch.tensor([0.5, 0.5]),
            t,
            2,
            dict(cfg(jobs[0]), method="hybrid", opd_weight=0.5, token_weight=0.0),
        )
        loss.backward()
        torch.testing.assert_close(
            x.grad, -0.25 * (a + t.detach() - old) + 0.005 * (1 - (ref - old).exp())
        )
        self.assertIsNone(t.grad)

    def test_top64(self):
        c = cfg(jobs[0])
        x = torch.linspace(-1, 1, 96).repeat(2, 1)
        y = torch.tensor([0, 95])
        ids, p, r, hit = teacher_support(x, y, 64)
        self.assertEqual(hit.tolist(), [False, True])
        self.assertLess(float(p.sum(-1).max()), 1.0)
        torch.testing.assert_close(r, torch.tensor([0.0, x.softmax(1)[1, 95]]))
        baseline = student_baseline(-x, ids, p)
        torch.testing.assert_close(
            baseline, ((-x).softmax(1)[:, 32:] * x.softmax(1)[:, 32:]).sum(-1)
        )
        a = torch.tensor([-1.0, 1.0])
        torch.testing.assert_close(combine(a, r, baseline, c), 0.5 * (a + r - baseline))

    def test_configs(self):
        checked = set()
        for name in jobs:
            c = cfg(name)
            env = c["env"]
            tr = read(DATA / env / "rl_train.jsonl")
            ids = {x["item_id"] for x in tr}
            self.assertEqual(sha(DATA / env / "rl_train.jsonl"), c["train_sha256"])
            self.assertEqual(sha(DATA / env / "rl_dev.jsonl"), c["dev_sha256"])
            for n in ["rl_test", "rl_dev", "sft_train_tasks"]:
                self.assertTrue(
                    ids.isdisjoint(
                        t["item_id"] for t in read(DATA / env / (n + ".jsonl"))
                    )
                )
            self.assertEqual(len(ids), c["train_tasks"])
            self.assertEqual(c["expected_trajectories"], 8 * len(ids))
            self.assertEqual(c["expected_updates"], math.ceil(len(ids) / 4))
            for path in [c["parent_checkpoint"], c["teacher_checkpoint"]]:
                ev = json.loads((Path(path) / "evaluation.json").read_text())["online"]
                self.assertEqual(ev["task_source_sha256"], c["dev_sha256"])
            for path, h in c["model_hashes"].items():
                if path not in checked:
                    self.assertEqual(sha(Path(path)), h)
                    checked.add(path)

    def test_full_gpu_update(self):
        torch.manual_seed(42)
        for name in jobs:
            c = cfg(name)
            s = Tiny().bfloat16()
            teacher = Tiny().bfloat16().requires_grad_(False)
            reference = Tiny().bfloat16().requires_grad_(False)
            reference.load_state_dict(s.state_dict())
            opt = MasterAdamW8bit(s, lr=1e-6)
            es = []
            for i in range(2):
                for j in range(8):
                    y = j + 2
                    lp = (
                        s.lm_head(s.embed(torch.tensor([1])))
                        .float()
                        .log_softmax(-1)[0, y]
                        .item()
                    )
                    es.append(
                        dict(
                            item_id=str(i),
                            attempt=j + 1,
                            reward=float(i * j % 2),
                            trace=[
                                dict(
                                    prompt_ids=[1],
                                    output_ids=[y],
                                    behavior_logprobs=[lp],
                                )
                            ],
                        )
                    )
            c["learning_rate"] = 1e-3
            res = update(s, teacher, reference, opt, es, c, 1, 10)
            self.assertEqual(res["nonconstant_groups"], 1)
            self.assertEqual(res["trajectories"], 16)
            self.assertEqual(res["tokens"], 16)
            self.assertTrue(res["parameters_changed"])
            if c["method"] == "token64":
                self.assertGreater(res["local_rms"], 0.0)
            self.assertTrue(
                all(
                    p.grad is None
                    for model in [teacher, reference]
                    for p in model.parameters()
                )
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
