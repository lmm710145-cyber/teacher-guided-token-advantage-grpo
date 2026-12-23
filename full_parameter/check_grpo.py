import unittest, torch
from grpo_core_full import group_advantages, pack_episode, loss


class TestGRPO(unittest.TestCase):
    def test_group_rewards(self):
        self.assertEqual(group_advantages([1] * 8), [0] * 8)
        a = group_advantages([0, 0.25, 0.5, 1])
        self.assertAlmostEqual(sum(a), 0)
        self.assertTrue(a[0] < a[1] < a[2] < a[3])

    def test_exact_prefix_packing(self):
        e = {
            "item_id": "x",
            "attempt": 1,
            "advantage": 1,
            "trace": [
                {
                    "prompt_ids": [1, 2],
                    "output_ids": [3, 4],
                    "behavior_logprobs": [-0.1, -0.2],
                },
                {
                    "prompt_ids": [1, 2, 3, 4, 5, 6],
                    "output_ids": [7],
                    "behavior_logprobs": [-0.3],
                },
            ],
        }
        p = pack_episode(e)
        self.assertEqual(len(p), 1)
        self.assertEqual(p[0]["positions"], [2, 3, 6])
        self.assertEqual(p[0]["trajectory_tokens"], 3)
        e["trace"][1]["prompt_ids"][2] = 99
        p = pack_episode(e)
        self.assertEqual(len(p), 2)
        self.assertEqual(sum(len(x["positions"]) for x in p), 3)

    def test_gradient_and_trajectory_denominators(self):
        new = torch.tensor([-0.5, -0.5, -0.5], requires_grad=True)
        old = new.detach().clone()
        ref = old.clone()
        a = torch.tensor([1.0, 1.0, -1.0])
        den = torch.tensor([4.0, 4.0, 2.0])
        l, _ = loss(new, old, ref, a, den)
        l.backward()
        torch.testing.assert_close(new.grad, torch.tensor([-0.25, -0.25, 0.5]))
        self.assertAlmostEqual(l.item(), 0)


if __name__ == "__main__":
    unittest.main()
