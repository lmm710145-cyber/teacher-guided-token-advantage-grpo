import os as _os, sys as _sys

"""Synchronous full-parameter GRPO: vLLM rollout, Transformers update, best-only exports."""
import argparse, gc, hashlib, json, math, os, random, shutil, subprocess, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from common import ROOT, DATA, read, tokenizer, dump, event, sha
from master_optimizer import MasterAdamW8bit
from grpo_core_full import group_advantages, pack_episode, logps, loss

VP = _os.environ.get("VLLM_PYTHON", _sys.executable)


def load(path, training):
    m = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    )
    m.config.use_cache = False
    if training:
        m.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        m.requires_grad_(False)
        m.eval()
    for module in m.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return m


def batches(rows, c):
    rows = sorted(rows, key=lambda f: len(f["input_ids"]))
    result = []
    chunk = []
    longest = 0
    for f in rows:
        n = len(f["input_ids"])
        assert n <= 8192
        if chunk and (
            len(chunk) >= c["micro_max"]
            or max(longest, n) * (len(chunk) + 1) > c["micro_token_budget"]
        ):
            result.append(chunk)
            chunk = []
            longest = 0
        chunk.append(f)
        longest = max(longest, n)
    if chunk:
        result.append(chunk)
    return result


def update(model, reference, opt, episodes, c, step, out):
    started = time.monotonic()
    groups = {
        g: [e for e in episodes if e["group"] == g]
        for g in set(e["group"] for e in episodes)
    }
    for group in groups.values():
        assert len(group) == c["group_size"]
        for e, adv in zip(group, group_advantages([x["reward"] for x in group])):
            e["advantage"] = adv
    if not any(e["advantage"] != 0 for e in episodes):
        return None
    features = [p for e in episodes for p in pack_episode(e)]
    chunks = batches(features, c)
    reference.cuda()
    ref_values = []
    dump(
        out / "status.json",
        {
            "state": "reference_logprobs",
            "step": step,
            "segments": len(features),
            "microbatches": len(chunks),
        },
    )
    with torch.inference_mode():
        for chunk in chunks:
            ref_values.append(logps(reference, chunk)[0].cpu())
    reference.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    model.cuda()
    opt.zero_grad()
    torch.cuda.reset_peak_memory_stats()
    warmup = c["warmup_steps"]
    factor = (
        step / warmup
        if step <= warmup
        else 0.1
        + 0.9
        * 0.5
        * (1 + math.cos(math.pi * (step - warmup) / (c["updates"] - warmup)))
    )
    for g in opt.param_groups:
        g["lr"] = c["learning_rate"] * factor
        g["weight_decay"] = 0.0
    metrics = {
        "loss": 0.0,
        "kl": 0.0,
        "clip_fraction": 0.0,
        "behavior_abs_error_sum": 0.0,
        "behavior_max_error": 0.0,
        "tokens": 0,
    }
    for index, (chunk, ref) in enumerate(zip(chunks, ref_values)):
        model.eval()
        with torch.no_grad():
            hf_old, _ = logps(model, chunk)
        old = torch.tensor(
            [v for f in chunk for v in f["behavior"]],
            device="cuda",
            dtype=torch.float32,
        )
        err = (hf_old - old).abs()
        if float(err.mean()) >= 0.1 or float(err.max()) >= 3.0:
            raise RuntimeError(
                f"Sampler/Transformers logprob mismatch: mean={err.mean().item()} max={err.max().item()}"
            )
        metrics["behavior_abs_error_sum"] += float(err.sum())
        metrics["behavior_max_error"] = max(
            metrics["behavior_max_error"], float(err.max())
        )
        metrics["tokens"] += len(old)
        model.train()
        new, owners = logps(model, chunk)
        advantages = torch.tensor([f["advantage"] for f in chunk], device="cuda")[
            owners
        ]
        denominators = torch.tensor(
            [f["trajectory_tokens"] * len(episodes) for f in chunk],
            device="cuda",
            dtype=torch.float32,
        )[owners]
        objective, stats = loss(
            new,
            old,
            ref.to("cuda"),
            advantages,
            denominators,
            c["kl_beta"],
            c["clip_epsilon"],
        )
        if not torch.isfinite(objective):
            raise RuntimeError("Nonfinite GRPO loss")
        objective.backward()
        metrics["loss"] += float(objective.detach())
        opt.accumulate_grad()
        for k, v in stats.items():
            metrics[k] += v
        del hf_old, old, err, new, owners, advantages, denominators, objective
        dump(
            out / "status.json",
            {
                "state": "backward",
                "step": step,
                "microbatch": index + 1,
                "microbatches": len(chunks),
            },
        )
    norm = opt.clip_grad_norm_(c["max_grad_norm"])
    assert torch.isfinite(norm)
    opt.step()
    torch.cuda.synchronize()
    opt.zero_grad()
    metrics.update(
        step=step,
        learning_rate=opt.param_groups[0]["lr"],
        grad_norm=float(norm),
        train_seconds=time.monotonic() - started,
        peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
        segments=len(features),
        microbatches=len(chunks),
        trajectories=len(episodes),
        nonconstant_groups=sum(
            len(set(e["reward"] for e in group)) > 1 for group in groups.values()
        ),
        behavior_mean_abs_error=metrics.pop("behavior_abs_error_sum")
        / metrics["tokens"],
    )
    model.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--reuse-rollout", action="store_true")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    out = a.config.parent
    if (out / "finished.json").exists():
        return
    torch.manual_seed(c["seed"])
    tok = tokenizer(c["size"])
    train = read(DATA / c["env"] / "rl_train.jsonl")
    dev = read(DATA / c["env"] / "rl_dev.jsonl")
    test = read(DATA / c["env"] / "rl_test.jsonl")
    ids = {x["item_id"] for x in train}
    assert len(ids) == len(train) and not ids & {x["item_id"] for x in dev + test}
    sft_ids = {x["item_id"] for x in read(DATA / c["env"] / "sft_train_tasks.jsonl")}
    assert not ids & sft_ids
    c.update(
        train_tasks=len(train),
        dev_tasks=len(dev),
        train_sha256=sha(DATA / c["env"] / "rl_train.jsonl"),
        dev_sha256=sha(DATA / c["env"] / "rl_dev.jsonl"),
    )
    dump(out / "effective_config.json", c)
    runtime = (
        Path("/tmp") / f"grpo-full-{c['env']}-{c['size']}{'-probe' if a.probe else ''}"
    )
    runtime.mkdir(exist_ok=True)
    policy = Path(c["parent_checkpoint"])
    step = 0
    cursor = 0
    started = time.time()
    orders = {}
    if a.resume:
        state = torch.load(
            runtime / "training_state.pt", map_location="cpu", weights_only=False
        )
        step = state["step"]
        cursor = state["cursor"]
        # FP32 masters reconstruct the exact committed policy even if a newer BF16 export exists.
        policy = Path(c["parent_checkpoint"])
    elif (out / "train.jsonl").exists() and not a.probe:
        raise RuntimeError("Existing training records; inspect before resume")
    model = load(policy, True)
    reference = load(c["parent_checkpoint"], False)
    opt = MasterAdamW8bit(model, lr=c["learning_rate"])
    assert all(p.requires_grad for p in model.parameters())
    c["total_parameters"] = sum(p.numel() for p in model.parameters())
    c["trainable_parameters"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    dump(out / "effective_config.json", c)
    if a.resume:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    baseline = json.loads(
        (Path(c["parent_checkpoint"]) / "evaluation.json").read_text()
    )
    online = baseline["online"]
    assert (
        online["tasks"] == len(dev) and online["task_source_sha256"] == c["dev_sha256"]
    )
    best = (online["success_rate"], online["mean_reward"])
    if (out / "best_metrics.json").exists():
        prior = json.loads((out / "best_metrics.json").read_text())
        best = tuple(prior["score"])
    else:
        dump(
            out / "best_metrics.json",
            {
                "step": 0,
                "score": best,
                "source": c["parent_checkpoint"],
                "online": online,
            },
        )
    if not (out / "best").exists():
        (out / "best").symlink_to(c["parent_checkpoint"], target_is_directory=True)

    def save_weights():
        target = runtime / "policy-writing"
        assert not target.exists()
        model.save_pretrained(target, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(target)
        dump(target / "policy_state.json", {"step": step, "cursor": cursor})
        current = runtime / "policy-current"
        if current.exists():
            shutil.rmtree(current)
        target.rename(current)
        return current

    def save_runtime():
        current = save_weights()
        # Bound RAM: never retain two ~23 GiB optimizer files in tmpfs simultaneously.
        (runtime / "training_state.pt").unlink(missing_ok=True)
        torch.save(
            {
                "step": step,
                "cursor": cursor,
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            runtime / "training_state.writing",
        )
        (runtime / "training_state.writing").replace(runtime / "training_state.pt")
        return current

    def evaluate():
        nonlocal best
        dest = out / f"dev-step-{step}"
        dump(out / "status.json", {"state": "dev_evaluation", "step": step})
        if not (dest / "summary.json").exists():
            with (out / f"dev-step-{step}.log").open("a") as log:
                subprocess.run(
                    [
                        VP,
                        "-u",
                        str(ROOT / "evaluate_fast.py"),
                        "--checkpoint",
                        str(policy),
                        "--size",
                        c["size"],
                        "--env",
                        c["env"],
                        "--out",
                        str(dest),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                    },
                )
        result = json.loads((dest / "summary.json").read_text())
        assert result["complete"] and result["tasks"] == len(dev)
        score = (result["success_rate"], result["mean_reward"])
        metrics = {"step": step, "score": score, "online": result}
        event(out / "metrics.jsonl", metrics)
        if score > best:
            target = out / "best-writing"
            assert not target.exists()
            shutil.copytree(policy, target)
            dump(target / "evaluation.json", metrics)
            dump(target / "grpo_config.json", c)
            previous = out / "best"
            if previous.is_symlink():
                previous.unlink()
            elif previous.exists():
                shutil.rmtree(previous)
            target.rename(previous)
            dump(out / "best_metrics.json", metrics)
            best = score

    empty = 0
    if a.resume:
        policy = save_weights()
    reuse_rollout = a.reuse_rollout
    try:
        while step < c["updates"]:
            jobs = []
            candidate = c["groups_per_update"]
            draw_start = cursor
            for group in range(candidate):
                epoch, index = divmod(cursor, len(train))
                cursor += 1
                if epoch not in orders:
                    order = list(range(len(train)))
                    random.Random(42 + epoch).shuffle(order)
                    orders[epoch] = order
                task = train[orders[epoch][index]]
                for attempt in range(1, c["group_size"] + 1):
                    jobs.append({"group": group, "task": task, "attempt": attempt})
            dump(runtime / "jobs.json", jobs)
            rollout = runtime / "rollout"
            if rollout.exists() and not reuse_rollout:
                shutil.rmtree(rollout)
            dump(
                out / "status.json",
                {
                    "state": "rollout",
                    "step": step + 1,
                    "cursor": cursor,
                    "trajectories": len(jobs),
                },
            )
            if not reuse_rollout:
                with (out / "rollout.log").open("a") as log:
                    subprocess.run(
                        [
                            VP,
                            "-u",
                            str(ROOT / "grpo_rollout.py"),
                            "--config",
                            str(a.config),
                            "--checkpoint",
                            str(policy),
                            "--jobs",
                            str(runtime / "jobs.json"),
                            "--out",
                            str(rollout),
                            "--step",
                            str(step + 1),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env={
                            **os.environ,
                            "OMP_NUM_THREADS": "1",
                            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                        },
                    )
            episodes = json.loads((rollout / "episodes.json").read_text())
            rs = json.loads((rollout / "summary.json").read_text())
            journal = {
                "step": step + 1,
                "cursor_start": draw_start,
                "cursor_end": cursor,
                **rs,
                "groups": [
                    {"item_id": g[0]["item_id"], "rewards": [e["reward"] for e in g]}
                    for group in range(candidate)
                    if (g := [e for e in episodes if e["group"] == group])
                ],
            }
            event(out / "rollouts.jsonl", journal)
            assert sorted(
                (e["group"], e["attempt"], e["item_id"]) for e in episodes
            ) == sorted((j["group"], j["attempt"], j["task"]["item_id"]) for j in jobs)
            if reuse_rollout:
                event(
                    out / "recovery-events.jsonl",
                    {
                        "step": step + 1,
                        "event": "reusing exact interrupted rollout; HF/vLLM logprob alignment will be rechecked",
                    },
                )
            reuse_rollout = False
            result = update(model, reference, opt, episodes, c, step + 1, out)
            if result is None:
                empty += 1
                event(
                    out / "skipped_batches.jsonl",
                    {
                        "step": step + 1,
                        "cursor": cursor,
                        "reason": "all group advantages zero",
                    },
                )
                if empty >= c["max_empty_batches"]:
                    raise RuntimeError(
                        "16 consecutive all-constant batches; stop rather than report empty optimizer updates"
                    )
                continue
            step += 1
            empty = 0
            result.update(
                rollout_seconds=rs["seconds"],
                native_mean_reward=rs["mean_reward"],
                success_rate=rs["success_rate"],
                cursor=cursor,
            )
            event(out / "train.jsonl", result)
            policy = save_runtime()
            if a.reuse_rollout and not (out / "recovery-completed.json").exists():
                dump(
                    out / "recovery-completed.json",
                    {
                        "committed_step": step,
                        "exact_rollout_reused": True,
                        "logprob_mean_abs_error": result["behavior_mean_abs_error"],
                    },
                )
            if a.probe:
                dump(out / "probe.json", result)
                return
            if step % c["eval_every"] == 0 or step == c["updates"]:
                evaluate()
            dump(
                out / "status.json",
                {
                    "state": "training",
                    "step": step,
                    "total_steps": c["updates"],
                    "elapsed_seconds": time.time() - started,
                },
            )
        dump(
            out / "finished.json",
            {"steps": step, "seconds": time.time() - started, "best": best},
        )
        dump(
            out / "status.json",
            {"state": "finished", "steps": step, "seconds": time.time() - started},
        )
        shutil.rmtree(runtime)
    except BaseException as exc:
        dump(out / "status.json", {"state": "failed", "step": step, "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
