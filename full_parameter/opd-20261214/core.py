import sys, gc, time, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from grpo_core_full import pack_episode, logps
from train_grpo_filtered import load, batches
from master_optimizer import MasterAdamW8bit


def objective(lp, teacher, total_tokens):
    advantage = (teacher - lp.detach()).detach()
    return -(advantage * lp).sum() / total_tokens


def release():
    gc.collect()
    torch.cuda.empty_cache()


def update(student, teacher, opt, episodes, c, step, total_steps):
    started = time.monotonic()
    fs = [f for e in episodes for f in pack_episode(dict(e, advantage=0.0))]
    assert fs
    count = sum(len(f["positions"]) for f in fs)
    assert count == sum(len(t["output_ids"]) for e in episodes for t in e["trace"])
    chunks = batches(
        fs, {"micro_max": c["micro_max"], "micro_token_budget": c["micro_token_budget"]}
    )
    teacher.cuda().eval()
    tlps = []
    with torch.inference_mode():
        for chunk in chunks:
            v, _ = logps(teacher, chunk)
            assert torch.isfinite(v).all()
            tlps.append(v.cpu())
    teacher.cpu()
    release()
    teacher_seconds = time.monotonic() - started
    student.cuda().train()
    opt.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    if step <= c["warmup_steps"]:
        lr = c["learning_rate"] * step / c["warmup_steps"]
    else:
        lr = c["learning_rate"] * (
            0.1
            + 0.45
            * (
                1
                + math.cos(
                    math.pi
                    * (step - c["warmup_steps"])
                    / max(1, total_steps - c["warmup_steps"])
                )
            )
        )
    for g in opt.param_groups:
        g["lr"] = lr
        g["weight_decay"] = 0.0
    errors = []
    kl = 0.0
    loss_sum = 0.0
    tokens = 0
    before = [p.detach().flatten()[:32].cpu().clone() for p in student.parameters()]
    for chunk, t in zip(chunks, tlps):
        lp, _ = logps(student, chunk)
        behavior = torch.tensor(
            [v for f in chunk for v in f["behavior"]], device="cuda"
        )
        err = (lp.detach() - behavior).abs()
        errors.append(err.cpu())
        teacher_lp = t.to("cuda")
        loss = objective(lp, teacher_lp, count)
        assert torch.isfinite(loss), "Nonfinite OPD loss"
        loss.backward()
        opt.accumulate_grad()
        loss_sum += float(loss.detach())
        kl += float((lp.detach() - teacher_lp).sum()) / count
        tokens += len(lp)
        del lp, behavior, err, teacher_lp, loss
    err = torch.cat(errors)
    assert float(err.mean()) < 0.1 and float(err.quantile(0.99)) < 1.0, (
        "Sampler/Transformers probability mismatch"
    )
    norm = opt.clip_grad_norm_(c["max_grad_norm"])
    assert torch.isfinite(norm)
    opt.step()
    torch.cuda.synchronize()
    opt.zero_grad()
    changed = any(
        not torch.equal(x, p.detach().flatten()[:32].cpu())
        for x, p in zip(before, student.parameters())
    )
    assert changed, "No observed parameter change"
    result = {
        "step": step,
        "lr": lr,
        "loss_surrogate": loss_sum,
        "sampled_reverse_kl": kl,
        "grad_norm_before_clip": float(norm),
        "tokens": tokens,
        "trajectories": len(episodes),
        "microbatches": len(chunks),
        "teacher_seconds": teacher_seconds,
        "update_seconds": time.monotonic() - started - teacher_seconds,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        "behavior_error_mean": float(err.mean()),
        "behavior_error_p99": float(err.quantile(0.99)),
        "parameters_changed": changed,
    }
    student.cpu()
    release()
    return result
