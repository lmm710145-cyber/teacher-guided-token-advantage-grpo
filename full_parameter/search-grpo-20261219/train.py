"""Fresh traversal from the randomized WebShop SFT final checkpoint."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import webshop_search as ws
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import torch
from common import ROOT, DATA, read, tokenizer, dump, sha
from master_optimizer import MasterAdamW8bit
from train_grpo_filtered import load, update, VP
from grpo_traversal import ordered_tasks, continuation_lr, next_boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    out = a.config.parent
    if (out / "finished.json").exists():
        return
    train = read(DATA / c["env"] / "rl_train.jsonl")
    dev = read(DATA / c["env"] / "rl_dev.jsonl")
    ids = {t["item_id"] for t in train}
    assert len(ids) == len(train) == c["train_tasks"]
    for split in ["rl_dev.jsonl", "rl_test.jsonl", "sft_train_tasks.jsonl"]:
        assert not ids & {t["item_id"] for t in read(DATA / c["env"] / split)}
    assert sha(DATA / c["env"] / "rl_train.jsonl") == c["train_sha256"]
    assert sha(DATA / c["env"] / "rl_dev.jsonl") == c["dev_sha256"]
    source = Path(c["parent_checkpoint"])
    assert (
        c["reference_checkpoint"] == str(source)
        and c["start_cursor"] == c["parent_grpo_step"] == 0
    )
    assert (
        ws.settings() == c["search_order"] and c["search_order"]["mode"] == "shuffled"
    )
    assert sha(source / "model.safetensors") == c["sft_weights_sha256"]
    prior = []
    order = ordered_tasks(train, c["seed"])
    assert prior == [t["item_id"] for t in order[: c["start_cursor"]]]
    dump(
        out / "coverage_plan.json",
        {
            "prior_tasks": prior,
            "remaining_tasks": [t["item_id"] for t in order[c["start_cursor"] :]],
            "train_sha256": c["train_sha256"],
            "parent_grpo_step": c["parent_grpo_step"],
        },
    )
    runtime = Path(c["runtime"])
    assert runtime.parent == Path("/dev/shm") and runtime.name.startswith(
        "agent-ws-grpo-20261219-"
    )
    runtime.mkdir(mode=0o700, exist_ok=True)
    assert not runtime.is_symlink() and runtime.stat().st_uid == os.getuid()
    if not a.resume and (runtime / "training_state.pt").exists():
        raise RuntimeError("Runtime exists; use --resume explicitly")
    if (
        not a.resume
        and not (out / "updates").exists()
        and not (runtime / "training_state.pt").exists()
    ):
        assert not list(runtime.iterdir()), (
            "Inspect nonempty runtime before fresh start"
        )
    torch.manual_seed(c["seed"])
    tok = tokenizer(c["size"])
    model = load(c["parent_checkpoint"], True)
    reference = load(c["reference_checkpoint"], False)
    opt = MasterAdamW8bit(model, lr=c["learning_rate"])
    c["total_parameters"] = sum(p.numel() for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())
    dump(out / "effective_config.json", c)
    state = {
        "step": 0,
        "cursor": c["start_cursor"],
        "pending": [],
        "next_eval": next_boundary(
            c["start_cursor"], c["start_cursor"], len(train), c["eval_every_tasks"]
        ),
        "started": time.time(),
        "finished": False,
    }
    if a.resume:
        saved = torch.load(
            runtime / "training_state.pt", map_location="cpu", weights_only=False
        )
        assert saved["config_sha256"] == sha(a.config)
        opt.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
    elif list((out / "updates").glob("*.json")):
        raise RuntimeError("Training records exist; refusing a fresh optimizer reset")
    baseline = json.loads((source / "evaluation.json").read_text())
    assert (
        baseline["step"] == c["parent_sft_step"]
        and baseline["online"]["search_order"] == ws.settings()
    )
    baseline["score"] = [
        baseline["online"]["success_rate"],
        baseline["online"]["mean_reward"],
    ]
    assert baseline["online"]["task_source_sha256"] == c["dev_sha256"]
    if not (out / "best_metrics.json").exists():
        dump(
            out / "best_metrics.json",
            {
                "local_step": 0,
                "step": c["parent_grpo_step"],
                "score": baseline["score"],
                "online": baseline["online"],
                "source": c["parent_checkpoint"],
            },
        )
    if not (out / "best").exists():
        (out / "best").symlink_to(c["parent_checkpoint"], target_is_directory=True)
    best = tuple(json.loads((out / "best_metrics.json").read_text())["score"])

    def status(phase, **extra):
        dump(
            out / "status.json",
            {
                "state": phase,
                "local_step": state["step"],
                "step": c["parent_grpo_step"] + state["step"],
                "cursor": state["cursor"],
                "covered_tasks": min(state["cursor"], len(train)),
                "train_tasks": len(train),
                "new_tasks": min(state["cursor"], len(train)) - c["start_cursor"],
                "pending_valid_groups": len(state["pending"]) // c["group_size"],
                "next_dev_new_tasks": state["next_eval"] - c["start_cursor"],
                "elapsed_seconds": time.time() - state["started"],
                **extra,
            },
        )

    def export_policy():
        target = runtime / "policy-writing"
        if target.exists():
            shutil.rmtree(target)
        model.save_pretrained(target, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(target)
        dump(
            target / "policy_state.json",
            {
                "step": c["parent_grpo_step"] + state["step"],
                "local_step": state["step"],
                "cursor": state["cursor"],
            },
        )
        current = runtime / "policy-current"
        if current.exists():
            shutil.rmtree(current)
        target.rename(current)
        return current

    def save_runtime():
        # 1.7B states fit two copies in tmpfs, so keep the previous commit until replacement.
        torch.save(
            {
                "config_sha256": sha(a.config),
                "state": state,
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            runtime / "training_state.writing",
        )
        (runtime / "training_state.writing").replace(runtime / "training_state.pt")

    def evaluate(final=False):
        nonlocal best
        covered = min(state["cursor"], len(train))
        new = covered - c["start_cursor"]
        dest = out / f"dev-tasks-{new}"
        status("dev_evaluation", final=final)
        if not (dest / "summary.json").exists():
            with (out / f"dev-tasks-{new}.log").open("a") as log:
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
        assert (
            result["complete"]
            and result["tasks"] == len(dev)
            and result["task_source_sha256"] == c["dev_sha256"]
        )
        assert (
            result["search_order"] == ws.settings()
            and result["greedy"]
            and result["search_pages"] > 0
        )
        score = (result["success_rate"], result["mean_reward"])
        metrics = {
            "step": c["parent_grpo_step"] + state["step"],
            "local_step": state["step"],
            "new_tasks": new,
            "covered_tasks": covered,
            "tail_refill_cursor": max(0, state["cursor"] - len(train)),
            "pending_valid_groups": len(state["pending"]) // c["group_size"],
            "score": score,
            "online": result,
            "final": final,
        }
        dump(dest / "evaluation.json", metrics)
        if score > best:
            target = out / "best-writing"
            if target.exists():
                shutil.rmtree(target)
            while shutil.disk_usage(out).free < 7.5 * 2**30:
                status("waiting_for_disk")
                time.sleep(30)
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

    policy = export_policy() if a.resume else Path(c["parent_checkpoint"])
    try:
        while not state["finished"]:
            # Evaluate at exactly 128 newly sampled tasks, even when a batch is unfinished.
            # Pending trajectories remain on-policy because evaluation does not update weights.
            if state["cursor"] >= state["next_eval"] and state["next_eval"] < len(
                train
            ):
                evaluate()
                state["next_eval"] = next_boundary(
                    c["start_cursor"],
                    state["cursor"],
                    len(train),
                    c["eval_every_tasks"],
                )
                save_runtime()
            if state["cursor"] >= len(train) and not state["pending"]:
                evaluate(final=True)
                state["finished"] = True
                save_runtime()
                break
            stop = (
                state["next_eval"]
                if state["cursor"] < len(train)
                else len(train) + c["max_candidate_groups_per_update"]
            )
            if state["cursor"] >= stop:
                raise RuntimeError(
                    "Final refill limit exhausted; refusing partial update"
                )
            rollout = runtime / "rollout"
            if rollout.exists():
                shutil.rmtree(rollout)
            dump(runtime / "pending.json", state["pending"])
            status("collecting_valid_groups", stop_cursor=stop)
            with (out / "rollout.log").open("a") as log:
                subprocess.run(
                    [
                        VP,
                        "-u",
                        str(ROOT / "grpo_collect_traversal.py"),
                        "--config",
                        str(a.config),
                        "--checkpoint",
                        str(policy),
                        "--out",
                        str(rollout),
                        "--step",
                        str(c["parent_grpo_step"] + state["step"] + 1),
                        "--cursor",
                        str(state["cursor"]),
                        "--stop-cursor",
                        str(stop),
                        "--pending",
                        str(runtime / "pending.json"),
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
            rs["search_order"] = ws.settings()
            assert (
                rs["cursor_start"] == state["cursor"]
                and rs["cursor_end"] > state["cursor"]
            )
            assert rs["train_sha256"] == c["train_sha256"] and rs[
                "policy_checkpoint"
            ] == str(policy)
            assert all(e["item_id"] in ids for e in episodes)
            rejected = {g["item_id"] for g in rs["groups"] if not g["accepted"]}
            assert not rejected & {e["item_id"] for e in episodes}
            state["cursor"] = rs["cursor_end"]
            state["pending"] = episodes
            if rs["batch_complete"]:
                lr = continuation_lr(c, state["step"] + 1, state["cursor"])
                result = update(
                    model,
                    reference,
                    opt,
                    episodes,
                    c,
                    c["parent_grpo_step"] + state["step"] + 1,
                    out,
                    learning_rate=lr,
                )
                state["step"] += 1
                state["pending"] = []
                result.update(
                    local_step=state["step"],
                    cursor=state["cursor"],
                    new_tasks=min(state["cursor"], len(train)) - c["start_cursor"],
                    rollout_seconds=rs["seconds"],
                    native_mean_reward=sum(e["reward"] for e in episodes)
                    / len(episodes),
                    success_rate=sum(e["success"] for e in episodes) / len(episodes),
                    task_ids=sorted({e["item_id"] for e in episodes}),
                    candidate_groups=rs["candidate_groups"],
                    discarded_groups=rs["discarded_groups"],
                )
                policy = export_policy()
                dump(out / "updates" / f"{state['step']:06d}.json", result)
            else:
                assert (
                    state["cursor"] == stop
                    and len(episodes) < c["trajectories_per_update"]
                )
            dump(out / "collections" / f"{rs['cursor_start']:06d}.json", rs)
            save_runtime()
            status("training")
        collections = [
            json.loads(p.read_text())
            for p in sorted((out / "collections").glob("*.json"))
        ]
        first_pass = [
            g["item_id"]
            for r in collections
            for g in r["groups"]
            if not g["tail_refill"]
        ]
        assert first_pass == [t["item_id"] for t in order[c["start_cursor"] :]]
        assert len(set(prior + first_pass)) == len(train)
        dump(
            out / "coverage.json",
            {
                "complete": True,
                "train_tasks": len(train),
                "prior_tasks": len(prior),
                "new_tasks": len(first_pass),
                "unique_tasks": len(set(prior + first_pass)),
                "discarded_groups": sum(r["discarded_groups"] for r in collections),
                "tail_refill_groups": sum(
                    g["tail_refill"] for r in collections for g in r["groups"]
                ),
                "all_task_ids": prior + first_pass,
            },
        )
        dump(
            out / "finished.json",
            {
                "local_steps": state["step"],
                "step": c["parent_grpo_step"] + state["step"],
                "seconds": time.time() - state["started"],
                "best": best,
                "covered_tasks": len(train),
            },
        )
        status("finished")
        shutil.rmtree(runtime)
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
