import os as _os, sys as _sys
import sys, os, json, time, math, shutil, subprocess, fcntl, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
from common import ROOT, DATA, read, dump, sha, tokenizer

sys.path.insert(0, str(ROOT / "mixed8-20261216"))
from core import load, MasterAdamW8bit, update, release

VP = _os.environ.get("VLLM_PYTHON", _sys.executable)

MIN_MODEL_BYTES = 3000000001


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
    runtime = out / "runtime"
    runtime.mkdir(exist_ok=True)
    statefile = runtime / "training_state.pt"
    scratch = Path(c["scratch"])
    scratch.mkdir(exist_ok=True, parents=True, mode=0o700)
    policy = scratch / "policy-current"
    total = math.ceil(len(train) / c["tasks_per_update"])
    assert c["group_size"] == 8 and c["env"] == "alfworld" and c["method"] == "token64"
    assert [c["token_weight"], c["grpo_weight"]] == json.loads(
        (HERE / "plan.json").read_text()
    )["token_then_trajectory"][out.name]
    assert (
        c["teacher_top_k"] == 64
        and c["opd_weight"] == 0
        and c["token_weight"] + c["grpo_weight"] == 1
    )
    assert total == c["expected_updates"]
    from grpo_traversal import ordered_tasks

    order = [t["item_id"] for t in ordered_tasks(train, c["seed"])]
    assert order == json.loads((HERE / "task-order.json").read_text())
    state = {"step": 0, "cursor": 0, "started": time.time(), "last_eval": 0}
    torch.manual_seed(c["seed"])
    student = load(c["parent_checkpoint"], True)
    teacher = load(c["teacher_checkpoint"], False)
    reference = load(c["parent_checkpoint"], False)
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
        raise RuntimeError("Missing persisted optimizer state")
    for f in (out / "updates").glob("*.json"):
        if int(f.stem) > state["step"]:
            archive = out / "rolled-back" / str(os.getpid())
            archive.mkdir(exist_ok=True, parents=True)
            f.rename(archive / f.name)
    if state.get("last_metric"):
        dump(out / "updates" / ("%06d.json" % state["step"]), state["last_metric"])
    baseline = json.loads(
        (Path(c["parent_checkpoint"]) / "evaluation.json").read_text()
    )["online"]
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
                "train_tasks": len(train),
                "total_updates": total,
                "updated": time.time(),
                **kw,
            },
        )

    def save():
        if shutil.disk_usage(out).free < 14 * 2**30:
            raise RuntimeError("Low disk: retaining prior checkpoint")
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
        target = scratch / "policy-writing"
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
            metrics["greedy"]
            and metrics["complete"]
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
                and state["cursor"] % c["eval_every_tasks"] == 0
                and state["last_eval"] != state["cursor"]
            ):
                evaluate()
            status("collecting")
            batch = scratch / "rollout"
            if batch.exists():
                shutil.rmtree(batch)
            with (out / "rollout.log").open("a") as log:
                subprocess.run(
                    [
                        VP,
                        "-u",
                        str(ROOT / "mixed8-20261216/collect.py"),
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
            episodes = json.loads((batch / "episodes.json").read_text())
            rs = json.loads((batch / "summary.json").read_text())
            assert rs["cursor_start"] == state["cursor"]
            assert rs["item_ids"] == order[state["cursor"] : rs["cursor_end"]]
            assert {e["item_id"] for e in episodes} == set(rs["item_ids"]) and len(
                episodes
            ) == 8 * len(rs["item_ids"])
            assert rs["cursor_end"] == min(
                state["cursor"] + c["tasks_per_update"], len(train)
            )
            status("teacher_scoring_and_update")
            metrics = update(
                student, teacher, reference, opt, episodes, c, state["step"] + 1, total
            )
            state["step"] += 1
            state["cursor"] = rs["cursor_end"]
            metrics.update(cursor=state["cursor"], rollout=rs)
            state["last_metric"] = metrics
            if (
                state["step"] == 1
                or state["step"] % c["checkpoint_interval"] == 0
                or state["step"] == total
            ):
                save()
            export()
            dump(out / "updates" / f"{state['step']:06d}.json", metrics)
            status("update_complete")
            if a.max_updates and state["step"] >= a.max_updates:
                status("ready_to_continue")
                return
        if state["last_eval"] != state["cursor"]:
            evaluate()
        all_rows = [
            json.loads(f.read_text()) for f in sorted((out / "updates").glob("*.json"))
        ]
        assert [v for x in all_rows for v in x["rollout"]["item_ids"]] == order
        assert sum(x["trajectories"] for x in all_rows) == len(train) * 8
        assert all(x["parameters_changed"] for x in all_rows)
        final = out / "final"
        if not final.exists():
            writing = out / "final-writing"
            if writing.exists():
                shutil.rmtree(writing)
            shutil.copytree(policy, writing)
            shutil.copyfile(
                out / ("dev-tasks-" + str(len(train))) / "evaluation.json",
                writing / "evaluation.json",
            )
            writing.rename(final)
            syncdir(out)
        assert (final / "model.safetensors").stat().st_size >= MIN_MODEL_BYTES
        dev = [json.loads(p.read_text()) for p in out.glob("dev-tasks-*/summary.json")]
        assert len(dev) == 6 and all(
            e["tasks"] == 135 and e["complete"] and e["greedy"] for e in dev
        )
        dump(
            out / "budget.json",
            dict(
                tasks=len(order),
                updates=len(all_rows),
                trajectories=sum(x["trajectories"] for x in all_rows),
                generated_tokens=sum(x["tokens"] for x in all_rows),
                dev_evals=len(dev),
                dev_tasks=135,
            ),
        )
        dump(
            out / "finished.json",
            {
                "complete": True,
                "step": state["step"],
                "covered_tasks": state["cursor"],
                "trajectories": sum(x["trajectories"] for x in all_rows),
                "started": state["started"],
                "finished": time.time(),
                "best_score": best_score,
            },
        )
        status("finished")
        # Retain latest full weights and best model; remove only this run's completed optimizer state.
        statefile.unlink()
        shutil.rmtree(scratch)
    except BaseException as e:
        status("failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
