import unittest, torch
from normalize import normalize, conditional_stats
from token_support import teacher_support, student_baseline


class Tests(unittest.TestCase):
    def test_exact(self):
        torch.manual_seed(33)
        for k in (1, 64, 129):
            s = torch.randn(8, 129, requires_grad=True)
            t = torch.randn_like(s)
            i, p, r, _ = teacher_support(t, torch.arange(8), k)
            b, sd = conditional_stats(s, i, p)
            q = s.softmax(-1)
            dense = torch.zeros_like(t).scatter_(1, i, p)
            mu = (dense * q).sum(-1)
            std = ((dense - mu[:, None]).square() * q).sum(-1).sqrt()
            torch.testing.assert_close(b, mu)
            torch.testing.assert_close(b, student_baseline(s, i, p))
            torch.testing.assert_close(std, sd, atol=1e-6, rtol=1e-4)
            self.assertFalse(sd.requires_grad or b.requires_grad)
            self.assertTrue(
                torch.allclose(
                    ((dense - b[:, None]) * q).sum(-1), torch.zeros(8), atol=1e-6
                )
            )

    def test_sign_floor_and_clip(self):
        raw = torch.tensor([-1.0, -0.00001, 0.0, 0.00001, 1.0], requires_grad=True)
        out, cap = normalize(raw, torch.zeros(5), 0.01, 3.0)
        torch.testing.assert_close(out, torch.tensor([-3.0, -0.001, 0.0, 0.001, 3.0]))
        self.assertEqual(cap.tolist(), [True, False, False, False, True])
        self.assertFalse(out.requires_grad)

    def test_degenerate(self):
        z = torch.tensor([[100.0, -100.0]])
        i, p, r, _ = teacher_support(-z, torch.tensor([0]), 1)
        mu, sd = conditional_stats(z, i, p)
        y, _ = normalize(r - mu, sd, 0.01, 3.0)
        self.assertEqual(y.item(), 0.0)

    def test_partition(self):
        s = torch.randn(10, 120)
        t = torch.randn_like(s)
        i, p, r, _ = teacher_support(t, torch.arange(10), 64)

        def solve(sl):
            mu, sd = conditional_stats(s[sl], i[sl], p[sl])
            return normalize(r[sl] - mu, sd, 0.01, 3.0)[0]

        torch.testing.assert_close(
            solve(slice(None)), torch.cat([solve(slice(3)), solve(slice(3, None))])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
