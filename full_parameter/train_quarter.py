import os as _os, sys as _sys
import webshop_search as ws

"""Fresh one-epoch WebShop SFT, durable exports every quarter, full dev evaluation."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finished.json").exists():
        return
    config = json.loads((ROOT / "runs/webshop-Qwen3-1.7B/config.json").read_text())
    config.update(
        version="quarter-sft-v1",
        epochs=1,
        evaluation_epochs=[0, 0.25, 0.5, 0.75, 1],
        micro=24,
        effective_batch=32,
        partial_batches="flush at quarter boundaries",
        checkpoint_retention="step 0/8/16/24/32 full exports; latest optimizer in /tmp tmpfs while running",
        resume=a.resume,
    )
    rows = json.loads(ws.prepared("webshop", "train").read_text())
    n = len(rows)
    cuts = [n * q // 4 for q in range(5)]
    total_steps = sum(math.ceil((r - l) / 32) for l, r in zip(cuts, cuts[1:]))
    warmup = math.ceil(total_steps * 0.1)
    assert total_steps == 32 and n == 991
    config.update(total_steps=total_steps, warmup_steps=warmup, quarter_boundaries=cuts)
    config.update(
        search_order=ws.settings(),
        prepared_sha256=sha(ws.prepared("webshop", "train")),
        train_max_length=max(len(r["input_ids"]) for r in rows),
    )
    if ws.settings()["mode"] == "shuffled":
        audit = json.loads((ws.folder() / "audit.json").read_text())
        assert audit["train"]["prepared_sha"] == config["prepared_sha256"] and audit[
            "dev"
        ]["prepared_sha"] == sha(ws.prepared("webshop", "dev"))
        assert (
            audit["train"]["raw_sha"] == config["source_sha256"]
            and audit["search_order"] == ws.settings()
        )
        config.update(shuffled_source_sha256=audit["train"]["sha"])
    if (out / "config.json").exists():
        prev = json.loads((out / "config.json").read_text())
        assert prev.get("search_order", {"mode": "original"}) == ws.settings() or (
            "search_order" not in prev and ws.settings()["mode"] == "original"
        )
    dump(out / "config.json", config)
    # Stable state path across --resume (whose config value changes).
    tmpstate = (
        Path("/tmp/qwen-webshop-quarter-20261209-training-state.pt")
        if ws.settings()["mode"] == "original"
        else Path("/tmp")
        / (
            "agent-search-"
            + __import__("hashlib").sha256(str(out.resolve()).encode()).hexdigest()[:16]
            + ".pt"
        )
    )
    tok = tokenizer("1.7B")
    step = 0
    completed_quarters = 0
    began = time.monotonic()
    if a.resume:
        saved = torch.load(tmpstate, map_location="cpu", weights_only=False)
        assert saved["out"] == str(out.resolve())
        step = saved["step"]
        completed_quarters = saved["quarter"]
        ckpt = out / f"checkpoint-step-{step}"
        model = AutoModelForCausalLM.from_pretrained(
            ckpt, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        opt = optimizer(model)
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
    else:
        if any(out.glob("checkpoint-step-*")):
            raise RuntimeError("Existing checkpoints; inspect and use --resume")
        if shutil.disk_usage(out).free < 4 * 1720574976 * 2 + 512 * 2**20:
            raise RuntimeError(
                "Insufficient disk for all four new retained checkpoints"
            )
        base = out / "checkpoint-step-0"
        base.mkdir()
        for source in (MODELS / "Qwen3-1.7B").iterdir():
            if source.is_file():
                if source.suffix == ".safetensors":
                    os.link(source, base / source.name)
                else:
                    shutil.copy2(source, base / source.name)
        tok.save_pretrained(base)
        dump(
            base / "milestone.json",
            {
                "step": 0,
                "epoch": 0,
                "actual_epoch": 0,
                "source": "original Qwen3-1.7B base; hardlinked immutable weights",
            },
        )
        model = load_model("1.7B")
        opt = optimizer(model)

    def evaluate(quarter, actual):
        checkpoint = out / f"checkpoint-step-{step}"
        dest = out / f"dev-step-{step}"
        if (checkpoint / "evaluation.json").exists():
            return
        model.eval()
        opt.zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
        dump(
            out / "status.json",
            {"state": "offline_evaluation", "step": step, "epoch": quarter / 4},
        )
        off = offline(model, tok, "webshop", 24)
        identities = [id(p) for p in model.parameters()]
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        assert identities == [id(p) for p in model.parameters()]
        dump(
            out / "status.json",
            {"state": "online_evaluation", "step": step, "epoch": quarter / 4},
        )
        if not (dest / "summary.json").exists():
            if dest.exists():
                dest.rename(out / f"dev-step-{step}-interrupted-{int(time.time())}")
            with (out / f"eval-step-{step}.log").open("w") as log:
                subprocess.run(
                    [
                        _os.environ.get("VLLM_PYTHON", _sys.executable),
                        "-u",
                        str(ROOT / "evaluate_fast.py"),
                        "--checkpoint",
                        str(checkpoint),
                        "--env",
                        "webshop",
                        "--size",
                        "1.7B",
                        "--out",
                        str(dest),
                        "--tasks-file",
                        str(DATA / "webshop/rl_dev.jsonl"),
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
        online = json.loads((dest / "summary.json").read_text())
        assert (
            online["complete"]
            and online["tasks"] == 413
            and online["search_order"] == ws.settings()
            and online["task_source_sha256"] == config["online_dev_selection_sha256"]
        )
        metrics = {
            "step": step,
            "epoch": quarter / 4,
            "actual_epoch": actual,
            "offline": off,
            "online": online,
        }
        dump(checkpoint / "evaluation.json", metrics)
        event(out / "metrics.jsonl", metrics)
        prior = (
            json.loads((out / "best_metrics.json").read_text())
            if (out / "best_metrics.json").exists()
            else None
        )
        if prior is None or (online["success_rate"], -off["nll"]) > (
            prior["online"]["success_rate"],
            -prior["offline"]["nll"],
        ):
            dump(out / "best_metrics.json", metrics)
            if (out / "best").is_symlink():
                (out / "best").unlink()
            (out / "best").symlink_to(checkpoint.name, target_is_directory=True)
        if quarter < 4:
            model.cuda()
            assert identities == [id(p) for p in model.parameters()]

    try:
        evaluate(completed_quarters, cuts[completed_quarters] / n)
        order = list(range(n))
        random.Random(42).shuffle(order)
        for q in range(completed_quarters, 4):
            ids = order[cuts[q] : cuts[q + 1]]
            model.train()
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0, len(ids), 32):
                selected = [rows[i] for i in ids[offset : offset + 32]]
                tokens = sum(r["target_tokens"] for r in selected)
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
                    * (1 + math.cos(math.pi * (step - warmup) / (total_steps - warmup)))
                )
                for group in opt.param_groups:
                    group["lr"] = 1e-5 * factor
                for pos in range(0, len(selected), 24):
                    batch = collate(selected[pos : pos + 24], tok)
                    loss = loss_sum(model, batch) / tokens
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    loss.backward()
                    lossval += loss.item()
                    opt.accumulate_grad()
                    del batch, loss
                norm = opt.clip_grad_norm_(1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite gradient")
                opt.step()
                torch.cuda.synchronize()
                event(
                    out / "train.jsonl",
                    {
                        "step": step,
                        "total_steps": total_steps,
                        "epoch": (cuts[q] + min(offset + 32, len(ids))) / n,
                        "loss": lossval,
                        "grad_norm": float(norm),
                        "lr": opt.param_groups[0]["lr"],
                        "trajectories": len(selected),
                        "target_tokens": tokens,
                        "seconds": time.monotonic() - t,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    },
                )
                dump(
                    out / "status.json",
                    {"state": "training", "step": step, "total_steps": total_steps},
                )
            opt.zero_grad()
            checkpoint = out / f"checkpoint-step-{step}"
            writing = out / f"checkpoint-step-{step}.writing"
            assert not checkpoint.exists() and not writing.exists()
            model.save_pretrained(
                writing, safe_serialization=True, max_shard_size="4GB"
            )
            tok.save_pretrained(writing)
            dump(writing / "run_config.json", config)
            dump(
                writing / "milestone.json",
                {"step": step, "epoch": (q + 1) / 4, "actual_epoch": cuts[q + 1] / n},
            )
            writing.rename(checkpoint)
            torch.save(
                {
                    "out": str(out.resolve()),
                    "step": step,
                    "quarter": q + 1,
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                },
                tmpstate.with_suffix(".writing"),
            )
            tmpstate.with_suffix(".writing").replace(tmpstate)
            evaluate(q + 1, cuts[q + 1] / n)
        dump(
            out / "finished.json",
            {
                "steps": step,
                "seconds": time.monotonic() - began,
                "checkpoints": [0, 8, 16, 24, 32],
            },
        )
        dump(out / "status.json", {"state": "finished", "steps": step})
        tmpstate.unlink(missing_ok=True)
    except BaseException as exc:
        dump(out / "status.json", {"state": "failed", "step": step, "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
