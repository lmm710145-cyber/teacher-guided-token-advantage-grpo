import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from core import objective
from grpo_core_full import pack_episode


class Checks(unittest.TestCase):
    def test_reverse_kl_gradient(self):
        z = torch.tensor([0.1, 0.2, -0.2, 0.4], dtype=torch.double, requires_grad=True)
        q = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.double)
        lp = z.log_softmax(0)
        p = lp.exp()
        exact = (p * (lp - q.log())).sum()
        g = torch.autograd.grad(exact, z, retain_graph=True)[0]
        surrogate = -(p.detach() * (q.log() - lp.detach()) * lp).sum()
        h = torch.autograd.grad(surrogate, z)[0]
        torch.testing.assert_close(g, h, atol=1e-12, rtol=1e-12)

    def test_token_objective_detached_teacher(self):
        lp = torch.tensor([-0.2, -0.3], requires_grad=True)
        t = torch.tensor([-0.1, -0.8], requires_grad=True)
        v = objective(lp, t, 2)
        v.backward()
        torch.testing.assert_close(lp.grad, torch.tensor([-0.05, 0.25]))
        self.assertIsNone(t.grad)

    def test_chunk_invariance(self):
        lp = torch.tensor([-0.2, -0.3, -0.7], requires_grad=True)
        t = torch.tensor([-0.1, -0.8, -0.4])
        a = objective(lp, t, 3)
        b = objective(lp[:1], t[:1], 3) + objective(lp[1:], t[1:], 3)
        torch.testing.assert_close(a, b)

    def test_feedback_exclusion(self):
        e = {
            "item_id": "x",
            "attempt": 1,
            "advantage": 0,
            "trace": [
                {"prompt_ids": [1, 2], "output_ids": [3], "behavior_logprobs": [-0.1]},
                {
                    "prompt_ids": [1, 2, 3, 4, 5],
                    "output_ids": [6, 7],
                    "behavior_logprobs": [-0.2, -0.3],
                },
            ],
        }
        fs = pack_episode(e)
        self.assertEqual(sum(len(f["positions"]) for f in fs), 3)
        self.assertEqual(fs[0]["positions"], [2, 5, 6])


if __name__ == "__main__":
    unittest.main()
