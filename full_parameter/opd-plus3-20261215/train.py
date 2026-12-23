import os as _os, sys as _sys
import sys, os, json, time, math, shutil, subprocess, fcntl, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
from common import ROOT, DATA, read, dump, sha, tokenizer
from core import load, MasterAdamW8bit, update, release

VP = _os.environ.get("VLLM_PYTHON", _sys.executable)


def syncdir(p):
    fd = os.open(str(p), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--max-updates", type=int)
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    out = a.config.parent
    lock = (out / "train.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "finished.json").exists():
        return
    train = read(DATA / c["env"] / "rl_train.jsonl")
    ids = {x["item_id"] for x in train}
    assert len(ids) == len(train) == c["train_tasks"]
    for split in ["sft_train_tasks", "rl_dev", "rl_test"]:
        assert not ids & {
            x["item_id"] for x in read(DATA / c["env"] / (split + ".jsonl"))
        }
    assert (
        sha(DATA / c["env"] / "rl_train.jsonl") == c["train_sha256"]
        and sha(DATA / c["env"] / "rl_dev.jsonl") == c["dev_sha256"]
    )
    for model_path, expected in c["model_hashes"].items():
        assert sha(Path(model_path)) == expected, "Source model changed"
    train = train * c["train_passes"]
    runtime = out / "runtime"
    runtime.mkdir(exist_ok=True)
    statefile = runtime / "training_state.pt"
    policy = runtime / "policy-current"
    total = math.ceil(len(train) / c["batch_size"])
    state = {"step": 0, "cursor": 0, "started": time.time(), "last_eval": 0}
    torch.manual_seed(c["seed"])
    student = load(c["parent_checkpoint"], True)
    teacher = load(c["teacher_checkpoint"], False)
    opt = MasterAdamW8bit(student, lr=c["learning_rate"])
    tok = tokenizer("1.7B")
    assert all(p.requires_grad for p in student.parameters()) and not any(
        p.requires_grad for p in teacher.parameters()
    )
    if statefile.exists():
        saved = torch.load(statefile, map_location="cpu", weights_only=False)
        assert saved["config_sha256"] == sha(a.config)
        opt.load_state_dict(saved["optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
    elif list((out / "updates").glob("*.json")):
        raise RuntimeError("Updates exist without a recovery state")
    baseline = json.loads(Path(c["baseline_evaluation_path"]).read_text())["online"]
    assert baseline["task_source_sha256"] == c["dev_sha256"]
    if not (out / "best_metrics.json").exists():
        dump(
            out / "best_metrics.json",
            {"step": 0, "online": baseline, "source": c["parent_checkpoint"]},
        )
        (out / "best").symlink_to(c["parent_checkpoint"], target_is_directory=True)
    best = json.loads((out / "best_metrics.json").read_text())["online"]
    best_score = (best["success_rate"], best["mean_reward"])

    def status(phase, **kw):
        dump(
            out / "status.json",
            {
                "state": phase,
                "pid": os.getpid(),
                "step": state["step"],
                "cursor": state["cursor"],
                "train_tasks": c["train_tasks"],
                "total_task_exposures": len(train),
                "total_updates": total,
                "updated": time.time(),
                **kw,
            },
        )

    def save():
        torch.save(
            {
                "config_sha256": sha(a.config),
                "state": state,
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            runtime / "state.writing",
        )
        with (runtime / "state.writing").open("rb") as f:
            os.fsync(f.fileno())
        (runtime / "state.writing").replace(statefile)
        syncdir(runtime)

    def export():
        target = runtime / "policy-writing"
        if target.exists():
            shutil.rmtree(target)
        student.save_pretrained(target, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(target)
        dump(target / "policy_state.json", state)
        if policy.exists():
            shutil.rmtree(policy)
        target.rename(policy)

    def evaluate():
        nonlocal best_score
        status("dev_evaluation")
        d = out / f"dev-tasks-{state['cursor']}"
        if not (d / "summary.json").exists():
            with (out / "evaluation.log").open("a") as log:
                subprocess.run(
                    [
                        VP,
                        "-u",
                        str(ROOT / "evaluate_fast.py"),
                        "--checkpoint",
                        str(policy),
                        "--size",
                        "1.7B",
                        "--env",
                        c["env"],
                        "--out",
                        str(d),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                )
        metrics = json.loads((d / "summary.json").read_text())
        assert (
            metrics["complete"]
            and metrics["tasks"] == c["dev_tasks"]
            and metrics["task_source_sha256"] == c["dev_sha256"]
        )
        record = {
            "step": state["step"],
            "cursor": state["cursor"],
            "online": metrics,
            "final": state["cursor"] == len(train),
        }
        dump(d / "evaluation.json", record)
        score = (metrics["success_rate"], metrics["mean_reward"])
        if score > best_score:
            new = out / "best-writing"
            previous = out / "best-previous"
            if new.exists():
                shutil.rmtree(new)
            shutil.copytree(policy, new)
            dump(new / "evaluation.json", record)
            if previous.is_symlink():
                previous.unlink()
            elif previous.exists():
                shutil.rmtree(previous)
            (out / "best").rename(previous)
            new.rename(out / "best")
            syncdir(out)
            dump(out / "best_metrics.json", record)
            if previous.is_symlink():
                previous.unlink()
            else:
                shutil.rmtree(previous)
            best_score = score
        state["last_eval"] = state["cursor"]
        save()

    try:
        export()
        if not statefile.exists():
            save()
        while state["cursor"] < len(train):
            if (
                state["cursor"]
                and state["cursor"] % 128 == 0
                and state["last_eval"] != state["cursor"]
            ):
                evaluate()
            status("collecting")
            batch = runtime / "rollout"
            if batch.exists():
                shutil.rmtree(batch)
            with (out / "rollout.log").open("a") as log:
                subprocess.run(
                    [
                        VP,
                        "-u",
                        str(HERE / "collect.py"),
                        "--config",
                        str(a.config),
                        "--policy",
                        str(policy),
                        "--out",
                        str(batch),
                        "--step",
                        str(state["step"] + 1),
                        "--cursor",
                        str(state["cursor"]),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                )
            episodes = read_episodes = json.loads((batch / "episodes.json").read_text())
            rs = json.loads((batch / "summary.json").read_text())
            assert rs["cursor_start"] == state["cursor"]
            assert {e["item_id"] for e in episodes} <= ids
            status("teacher_scoring_and_update")
            metrics = update(
                student, teacher, opt, episodes, c, state["step"] + 1, total
            )
            state["step"] += 1
            state["cursor"] = rs["cursor_end"]
            metrics.update(cursor=state["cursor"], rollout=rs)
            save()
            export()
            dump(out / "updates" / f"{state['step']:06d}.json", metrics)
            status("update_complete")
            if a.max_updates and state["step"] >= a.max_updates:
                status("ready_to_continue")
                return
        if state["last_eval"] != state["cursor"]:
            evaluate()
        dump(
            out / "finished.json",
            {
                "complete": True,
                "step": state["step"],
                "covered_tasks": c["train_tasks"],
                "task_exposures": state["cursor"],
                "passes": c["train_passes"],
                "started": state["started"],
                "finished": time.time(),
                "best_score": best_score,
            },
        )
        status("finished")
        # Retain latest full weights and best model; remove only this run's completed optimizer state.
        statefile.unlink()
    except BaseException as e:
        status("failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
