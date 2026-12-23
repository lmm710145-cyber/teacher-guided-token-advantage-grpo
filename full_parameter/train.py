import os as _os, sys as _sys
import webshop_search as ws
import argparse, gc, json, math, os, random, shutil, subprocess, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from common import (
    ROOT,
    MODELS,
    DATA,
    tokenizer,
    load_model,
    optimizer,
    collate,
    loss_sum,
    event,
    dump,
    sha,
)
from evaluate import offline
from checkpoint_retention import retain_epoch, record_epoch_evaluation

p = argparse.ArgumentParser()
p.add_argument("--size", required=True)
p.add_argument("--env", required=True)
p.add_argument("--micro", type=int, required=True)
p.add_argument("--effective-batch", type=int, default=32)
p.add_argument("--resume", action="store_true")
args = p.parse_args()
out = ROOT / "runs" / f"{args.env}-Qwen3-{args.size}"
out.mkdir(parents=True, exist_ok=True)
if (out / "finished.json").exists():
    raise SystemExit("Already finished; refusing overwrite")
if (out / "latest").exists() and not args.resume:
    raise SystemExit("Existing checkpoint; use --resume")
rows = json.loads(ws.prepared(args.env, "train").read_text())
tok = tokenizer(args.size)
config = {
    **vars(args),
    "version": "v2-fp32-master-vllm",
    "epochs": 3,
    "evaluation_epochs": [1, 2, 3],
    "lr": 1e-5,
    "warmup_ratio": 0.1,
    "lr_scheduler": "cosine to 0.1x",
    "weight_decay": 0.01,
    "betas": [0.9, 0.95],
    "eps": 1e-8,
    "max_grad_norm": 1.0,
    "optimizer": "AdamW8bit on FP32 master parameters; CPU offload, per-parameter CUDA updates",
    "master_dtype": "float32",
    "gradient_accumulation_dtype": "float32 on CPU",
    "weight_dtype": "bfloat16",
    "full_parameter_training": True,
    "gradient_checkpointing": True,
    "attention": "sdpa",
    "seed": 42,
    "training_trajectories": len(rows),
    "source_sha256": sha(DATA / args.env / "sft_train.jsonl"),
    "train_max_length": max(len(r["input_ids"]) for r in rows),
    "truncation": False,
    "effective_batch_unit": "trajectories",
    "partial_batches": "flush at half-epoch boundaries",
    "loss": "assistant-body/eos token-weighted NLL; user,headers,empty-think masked",
    "checkpoint_retention": "every integer epoch full model export + best/latest; optimizer latest only while running",
    "online_dev_tasks": 135 if args.env == "alfworld" else 413,
    "online_dev_selection_sha256": sha(DATA / args.env / "rl_dev.jsonl"),
    "offline_dev_trajectories": 126 if args.env == "alfworld" else 391,
    "online_backend": "vllm 0.33.0, prefix cache, CUDA graphs, parallel CPU env workers",
    "online_greedy": True,
    "online_max_new_tokens": 256,
    "online_context_limit": 8192,
    "online_step_limit": 50 if args.env == "alfworld" else 15,
}
if args.env == "webshop":
    config.update(
        search_order=ws.settings(), prepared_sha256=sha(ws.prepared("webshop", "train"))
    )
step = 0
resume_epoch = 0.0
pending_eval = False
best = None
start = time.monotonic()
if args.resume:
    model = AutoModelForCausalLM.from_pretrained(
        out / "latest", dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = optimizer(model)
    saved = torch.load(
        out / "latest/training_state.pt", map_location="cpu", weights_only=False
    )
    opt.load_state_dict(saved["optimizer"])
    step = saved["step"]
    resume_epoch = saved["epoch"]
    pending_eval = not (out / "latest/evaluation.json").exists()
    del saved
    if not pending_eval:
        prior = json.loads((out / "latest/evaluation.json").read_text())
        pending_eval = (
            prior["online"].get("task_source_sha256")
            != config["online_dev_selection_sha256"]
        )
    if (out / "best_metrics.json").exists():
        b = json.loads((out / "best_metrics.json").read_text())
        assert (
            b["online"].get("task_source_sha256")
            == config["online_dev_selection_sha256"]
        ), "Reevaluate saved best on the current dev set before resuming"
        best = (b["online"]["success_rate"], -b["offline"]["nll"])
    if resume_epoch in config["evaluation_epochs"]:
        retain_epoch(out / "latest", out, resume_epoch, step)
    if (out / "best_metrics.json").exists():
        retain_epoch(out / "best", out, b["epoch"], b["step"])
        record_epoch_evaluation(out, b["epoch"], b)
else:
    model = load_model(args.size)
    opt = optimizer(model)
config["total_parameters"] = sum(x.numel() for x in model.parameters())
config["trainable_parameters"] = sum(
    x.numel() for x in model.parameters() if x.requires_grad
)
dump(out / "config.json", config)


def save_checkpoint(epoch):
    tmp = out / "checkpoint-writing"
    if tmp.exists():
        raise RuntimeError("Incomplete checkpoint found; inspect before resuming")
    # Remove the preceding scratch optimizer state before rotation to bound disk usage.
    # Complete prior model exports remain intact; interrupted optimizer writes are never resumed.
    old = out / "latest/training_state.pt"
    expected = sum(p.numel() for p in model.parameters()) * 8
    recoverable = old.stat().st_size if old.exists() else 0
    if shutil.disk_usage(out).free + recoverable < expected + 2 * 2**30:
        raise RuntimeError("Insufficient disk for next master-weight checkpoint")
    if old.exists():
        old.unlink()
    tmp.mkdir()
    model.save_pretrained(tmp, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(tmp)
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "step": step,
            "epoch": epoch,
            "version": config["version"],
        },
        tmp / "training_state.pt",
    )
    dump(tmp / "run_config.json", config)
    if (out / "latest").exists():
        shutil.rmtree(out / "latest")
    tmp.rename(out / "latest")
    retain_epoch(out / "latest", out, epoch, step)


def mark_best():
    target = out / "best"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    for file in (out / "latest").iterdir():
        if file.name != "training_state.pt":
            os.link(file, target / file.name)


def evaluate_checkpoint(milestone, actual):
    global best
    model.eval()
    opt.zero_grad()
    gc.collect()
    torch.cuda.empty_cache()
    dump(
        out / "status.json",
        {"state": "offline_evaluation", "epoch": milestone, "step": step},
    )
    off = offline(model, tok, args.env, args.micro)
    dump(out / f"offline-epoch-{milestone:.1f}.json", off)
    before = [id(p) for p in model.parameters()]
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    assert before == [id(p) for p in model.parameters()]
    destination = out / f"dev-epoch-{milestone:.1f}"
    if destination.exists():
        destination.rename(
            out / f"dev-epoch-{milestone:.1f}-interrupted-{int(time.time())}"
        )
    dump(
        out / "status.json",
        {"state": "online_evaluation", "epoch": milestone, "step": step},
    )
    with (out / f"eval-epoch-{milestone:.1f}.log").open("w") as log:
        subprocess.run(
            [
                _os.environ.get("VLLM_PYTHON", _sys.executable),
                "-u",
                str(ROOT / "evaluate_fast.py"),
                "--checkpoint",
                str(out / "latest"),
                "--size",
                args.size,
                "--env",
                args.env,
                "--out",
                str(destination),
                "--tasks-file",
                str(DATA / args.env / "rl_dev.jsonl"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env={
                **os.environ,
                "SFT_CPU_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            },
        )
    metrics = {
        "epoch": milestone,
        "actual_epoch": actual,
        "step": step,
        "protocol": config["version"],
        "offline": off,
        "online": json.loads((destination / "summary.json").read_text()),
    }
    event(out / "metrics.jsonl", metrics)
    dump(out / f"metrics-epoch-{milestone:.1f}.json", metrics)
    dump(out / "latest/evaluation.json", metrics)
    record_epoch_evaluation(out, milestone, metrics)
    score = (metrics["online"]["success_rate"], -metrics["offline"]["nll"])
    if best is None or score > best:
        best = score
        mark_best()
        dump(out / "best_metrics.json", metrics)
    if milestone < 3:
        model.cuda()
        assert before == [id(p) for p in model.parameters()]
        gc.collect()
        torch.cuda.empty_cache()


halves = [len(rows) // 2, len(rows) - len(rows) // 2]
total_steps = 3 * sum(math.ceil(n / args.effective_batch) for n in halves)
warmup = max(1, math.ceil(total_steps * 0.1))
try:
    for epoch in range(3):
        order = list(range(len(rows)))
        random.Random(42 + epoch).shuffle(order)
        for half in range(2):
            milestone = epoch + (half + 1) / 2
            actual = epoch + (halves[0] if half == 0 else len(rows)) / len(rows)
            if milestone <= resume_epoch:
                if (
                    milestone == resume_epoch
                    and pending_eval
                    and milestone in config["evaluation_epochs"]
                ):
                    evaluate_checkpoint(milestone, actual)
                continue
            ids = order[: halves[0]] if half == 0 else order[halves[0] :]
            model.train()
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(ids), args.effective_batch):
                selected = [
                    rows[i] for i in ids[offset : offset + args.effective_batch]
                ]
                n = sum(r["target_tokens"] for r in selected)
                opt.zero_grad()
                lossval = 0.0
                t = time.monotonic()
                step += 1
                factor = (
                    step / warmup
                    if step <= warmup
                    else 0.1
                    + 0.9
                    * 0.5
                    * (
                        1
                        + math.cos(
                            math.pi * (step - warmup) / max(1, total_steps - warmup)
                        )
                    )
                )
                for group in opt.param_groups:
                    group["lr"] = 1e-5 * factor
                for pos in range(0, len(selected), args.micro):
                    batch = collate(selected[pos : pos + args.micro], tok)
                    loss = loss_sum(model, batch) / n
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    loss.backward()
                    lossval += loss.item()
                    opt.accumulate_grad()
                    del batch, loss
                norm = opt.clip_grad_norm_(1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite gradients")
                update = time.monotonic()
                opt.step()
                torch.cuda.synchronize()
                event(
                    out / "train.jsonl",
                    {
                        "step": step,
                        "total_steps": total_steps,
                        "epoch": epoch
                        + (
                            sum(halves[:half])
                            + min(offset + args.effective_batch, len(ids))
                        )
                        / len(rows),
                        "loss": lossval,
                        "grad_norm": float(norm),
                        "lr": opt.param_groups[0]["lr"],
                        "trajectories": len(selected),
                        "target_tokens": n,
                        "seconds": time.monotonic() - t,
                        "optimizer_seconds": time.monotonic() - update,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    },
                )
                dump(
                    out / "status.json",
                    {
                        "state": "training",
                        "step": step,
                        "total_steps": total_steps,
                        "elapsed_seconds": time.monotonic() - start,
                    },
                )
            opt.zero_grad()
            if milestone in config["evaluation_epochs"]:
                save_checkpoint(milestone)
                evaluate_checkpoint(milestone, actual)
    (out / "latest/training_state.pt").unlink()
    dump(
        out / "finished.json",
        {"seconds": time.monotonic() - start, "steps": step, "best": best},
    )
    dump(
        out / "status.json", {"state": "finished", "seconds": time.monotonic() - start}
    )
except BaseException as exc:
    if not isinstance(exc, SystemExit):
        dump(out / "status.json", {"state": "failed", "error": repr(exc), "step": step})
    raise
