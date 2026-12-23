import math
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def group_advantages(rewards):
    assert rewards and all(math.isfinite(r) for r in rewards)
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / len(rewards))
    return [(r - mean) / (std + 1e-6) for r in rewards]


def pack_episode(e):
    turns = e["trace"]
    assert turns
    last = turns[-1]
    ids = last["prompt_ids"] + last["output_ids"]
    main = {"input_ids": ids, "positions": [], "behavior": []}
    pieces = []
    for t in turns:
        start = len(t["prompt_ids"])
        end = start + len(t["output_ids"])
        if ids[:start] == t["prompt_ids"] and ids[start:end] == t["output_ids"]:
            main["positions"].extend(range(start, end))
            main["behavior"].extend(t["behavior_logprobs"])
        else:
            pieces.append(
                {
                    "input_ids": t["prompt_ids"] + t["output_ids"],
                    "positions": list(range(start, end)),
                    "behavior": t["behavior_logprobs"],
                }
            )
    if main["positions"]:
        pieces.append(main)
    total = sum(len(t["output_ids"]) for t in turns)
    assert sum(len(p["positions"]) for p in pieces) == total
    for p in pieces:
        assert len(p["positions"]) == len(set(p["positions"])) == len(p["behavior"])
        p.update(
            advantage=e["advantage"],
            trajectory_tokens=total,
            item_id=e["item_id"],
            attempt=e["attempt"],
        )
    return pieces


def logps(model, features, chunk=32):
    device = next(model.parameters()).device
    length = max(len(f["input_ids"]) for f in features)
    x = torch.full((len(features), length), 151643, dtype=torch.long, device=device)
    attention = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i, f in enumerate(features):
        n = len(f["input_ids"])
        x[i, :n] = torch.tensor(f["input_ids"], device=device)
        attention[i, :n] = 1
        mask[i, f["positions"]] = True
    assert not mask[:, 0].any()
    hidden = model.model(
        input_ids=x, attention_mask=attention, use_cache=False
    ).last_hidden_state[:, :-1]
    target_mask = mask[:, 1:]
    h = hidden[target_mask]
    targets = x[:, 1:][target_mask]
    owners = torch.arange(len(features), device=device)[:, None].expand_as(target_mask)[
        target_mask
    ]

    def head(z, weight, y):
        return -F.cross_entropy(F.linear(z, weight).float(), y, reduction="none")

    values = []
    for start in range(0, len(targets), chunk):
        args = (
            h[start : start + chunk],
            model.lm_head.weight,
            targets[start : start + chunk],
        )
        values.append(
            checkpoint(head, *args, use_reentrant=False)
            if torch.is_grad_enabled()
            else head(*args)
        )
    return torch.cat(values), owners


def loss(new, old, ref, advantages, denominators, beta=0.01, clip=0.2):
    ratio = (new - old).exp()
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages
    )
    delta = ref - new
    kl = delta.exp() - delta - 1
    result = ((-surrogate + beta * kl) / denominators).sum()
    return result, {
        "kl": float((kl.detach() / denominators).sum()),
        "clip_fraction": float(
            ((ratio.detach().sub(1).abs() > clip) / denominators).sum()
        ),
    }
