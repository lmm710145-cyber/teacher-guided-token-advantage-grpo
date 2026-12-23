"""Normalize only the local teacher advantage using the frozen pre-update policy."""

import torch


@torch.no_grad()
def conditional_stats(logits, top_ids, teacher_probabilities):
    # Outside teacher top-k the reward is zero. Keep the off-support probability.
    z = logits.float()
    q = (z.gather(1, top_ids.long()) - z.logsumexp(-1, keepdim=True)).exp()
    p = teacher_probabilities.float()
    mu = (q * p).sum(-1)
    tail = (1.0 - q.sum(-1)).clamp_min(0.0)
    variance = (q * (p - mu[:, None]).square()).sum(-1) + tail * mu.square()
    return mu, variance.sqrt()


@torch.no_grad()
def normalize(raw, sigma, floor, cap):
    if floor <= 0 or cap <= 0:
        raise ValueError("Both safeguards must be positive")
    scaled = raw / sigma.clamp_min(floor)
    return scaled.clamp(-cap, cap), scaled.abs() > cap
