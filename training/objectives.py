"""Teacher probability rewards; deliberately NOT log-ratio OPD.

All distributions have temperature one. Top-K is a support mask, not a
renormalization. The baseline and advantages are fixed before optimizer.step.
"""

import torch

TOKEN_ADVANTAGE_MODES = ("centered", "reward_only", "trajectory_only")


@torch.no_grad()
def teacher_support(logits, sampled_ids, k):
    if not 1 <= k <= logits.shape[-1]:
        raise ValueError("top_k must be within the vocabulary")
    logits = logits.float()
    values, ids = logits.topk(k, dim=-1)
    probabilities = (values - logits.logsumexp(-1, keepdim=True)).exp()
    hit = ids.eq(sampled_ids[:, None])
    reward = (probabilities * hit).sum(-1)
    return ids, probabilities, reward, hit.any(-1)


@torch.no_grad()
def student_baseline(logits, top_ids, teacher_probabilities):
    logits = logits.float()
    student_probabilities = (
        logits.gather(-1, top_ids.long()) - logits.logsumexp(-1, keepdim=True)
    ).exp()
    return (student_probabilities * teacher_probabilities).sum(-1)


def combine_advantages(
    trajectory_advantage, reward, baseline, token_lambda, *, mode="centered"
):
    if token_lambda < 0:
        raise ValueError("token_lambda must be nonnegative")
    if mode not in TOKEN_ADVANTAGE_MODES:
        raise ValueError("Unknown token advantage mode: " + str(mode))
    if mode == "reward_only":
        local = reward.detach()
    elif mode == "trajectory_only":
        local = torch.zeros_like(reward)
    else:
        local = (reward - baseline).detach()
    combined = trajectory_advantage.detach() + token_lambda * local
    return combined.detach(), local


@torch.no_grad()
def advantage_diagnostics(features, config):
    """Token-weighted summaries, independent of feature segmentation and autograd."""
    if not features:
        raise ValueError("Cannot diagnose an empty batch")

    def cat(key):
        return torch.cat([f[key].detach().float().cpu() for f in features])

    r, b, local, total, mass, hit = [
        cat(key)
        for key in (
            "token_reward",
            "token_baseline",
            "token_advantage",
            "combined_advantage",
            "teacher_topk_mass",
            "teacher_topk_hit",
        )
    ]
    g = torch.cat(
        [
            torch.full_like(f["token_advantage"].detach().float().cpu(), f["advantage"])
            for f in features
        ]
    )
    if not g.numel() or any(
        v.shape != g.shape or not torch.isfinite(v).all()
        for v in (g, r, b, local, total, mass, hit)
    ):
        raise ValueError("Expected aligned finite per-token diagnostic signals")
    nonzero = g != 0
    both_nonzero = nonzero & (local != 0)
    weighted = config["token_lambda"] * local
    rms = lambda x: float(x.square().mean().sqrt())
    trajectory_rms = rms(g)
    return dict(
        teacher_top_k=config["teacher_top_k"],
        token_lambda=config["token_lambda"],
        token_advantage_mode=config.get("token_advantage_mode", "centered"),
        diagnostic_tokens=g.numel(),
        diagnostic_weighting="generated_token_mean",
        reward_mean=float(r.mean()),
        baseline_mean=float(b.mean()),
        local_mean=float(local.mean()),
        local_rms=rms(local),
        local_min=float(local.min()),
        local_max=float(local.max()),
        raw_centered_local_rms=rms(r - b),
        trajectory_rms=trajectory_rms,
        weighted_local_rms=rms(weighted),
        combined_rms=rms(total),
        weighted_local_to_trajectory_rms=rms(weighted) / trajectory_rms
        if trajectory_rms
        else None,
        teacher_topk_mass_mean=float(mass.mean()),
        teacher_topk_hit_rate=float(hit.mean()),
        zero_trajectory_advantage_token_fraction=float((~nonzero).float().mean()),
        negative_trajectory_positive_local_fraction=float(
            ((g < 0) & (local > 0)).float().mean()
        ),
        trajectory_local_sign_conflict_fraction=float((g * local < 0).float().mean()),
        nonzero_signal_sign_conflict_rate=float(
            (g[both_nonzero] * local[both_nonzero] < 0).float().mean()
        )
        if both_nonzero.any()
        else None,
        nonzero_trajectory_sign_flip_rate=float(
            (total[nonzero] * g[nonzero] < 0).float().mean()
        )
        if nonzero.any()
        else None,
    )


@torch.no_grad()
def clipping_diagnostics(ratio, advantage, weights, epsilon):
    """Distinguish out-of-band ratios from the clipped branch of PPO's min."""
    r, a, w = ratio.detach(), advantage.detach(), weights.detach()
    outside = (r - 1).abs() > epsilon
    active = ((a > 0) & (r > 1 + epsilon)) | ((a < 0) & (r < 1 - epsilon))
    return dict(
        ratio_outside_clip_fraction=float((outside * w).sum()),
        active_policy_clip_fraction=float((active * w).sum()),
    )


def clipped_objective(
    new_logp, old_logp, reference_logp, advantage, weights, epsilon=0.2, beta=0.01
):
    """Per-trajectory token mean, then mean over trajectories, including zeros."""
    ratio = (new_logp - old_logp.detach()).exp()
    advantage = advantage.detach()
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage
    )
    policy = -(surrogate * weights).sum()
    delta = reference_logp.detach() - new_logp
    kl = ((delta.exp() - delta - 1) * weights).sum()
    return policy + beta * kl, policy, kl, ratio
