import os as _os, sys as _sys
import sys, os, json, time, math, shutil, subprocess, fcntl, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
from common import ROOT, DATA, read, dump, sha, tokenizer
import webshop_search as ws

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
    assert (
        ws.settings()
        == c["search_order"]
        == dict(mode="shuffled", seed=42, epoch=0, version="page-sha256-v1")
    )
    impl = ROOT / Path(c["original_config"]).parent.parent
    sys.path.insert(0, str(impl))
    from core import load, MasterAdamW8bit, update, release

    opd = c["method"] == "opd"
    scratch = Path(c["scratch"])
    assert (
        scratch.parent == Path("/dev/shm")
        and scratch.name.startswith("agent-ws-distill-")
        and not scratch.is_symlink()
    )
    scratch.mkdir(exist_ok=True, mode=0o700)
    assert scratch.stat().st_uid == os.getuid()
    runtime = scratch
    statefile = runtime / "training_state.pt"
    policy = runtime / "policy-current"
    from grpo_traversal import ordered_tasks

    order = [
        t["item_id"]
        for n in range(c["train_passes"])
        for t in ordered_tasks(
            train, c["seed"], epoch=c.get("task_order_start_epoch", 0) + n
        )
    ]
    total = math.ceil(len(order) / c["tasks_per_update"])
    assert total == c["expected_updates"]
    if opd:
        assert (
            c["group_size"] == 1 and c["batch_size"] == 32 and c["reward_weight"] == 0
        )
    else:
        assert c["grpo_weight"] == 0.5 and c["group_size"] == 8 and c["kl_beta"] == 0.01
        assert (c["method"] == "hybrid" and c["opd_weight"] == 0.5) or (
            c["method"] == "token64"
            and c["teacher_top_k"] == 64
            and c["token_weight"] == 0.5
        )
    state = {"step": 0, "cursor": 0, "started": time.time(), "last_eval": 0}
    torch.manual_seed(c["seed"])
    student = load(c["parent_checkpoint"], True)
    teacher = load(c["teacher_checkpoint"], False)
    reference = None if opd else load(c["parent_checkpoint"], False)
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
    assert (
        baseline["task_source_sha256"] == c["dev_sha256"]
        and baseline["search_order"] == ws.settings()
    )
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
                "train_tasks": len(order),
                "total_updates": total,
                "updated": time.time(),
                **kw,
            },
        )

    # If phase 1 won overall, the second phase's own best can be a third OPD export.
    # Only move this auxiliary copy, never the overall best or final.
    if (
        out.name == "hybrid"
        and (HERE / "opd-best").exists()
        and shutil.disk_usage(out).free < 17 * 2**30
    ):
        import tempfile

        p = HERE / "opd-plus3/best"
        if (
            p.is_dir()
            and not p.is_symlink()
            and not p.samefile(HERE / "opd-best")
            and not (p / "model.safetensors").samefile(
                HERE / "opd-final/model.safetensors"
            )
        ):
            dest = Path(tempfile.mkdtemp(dir="/tmp", prefix="agent-aux-opd-")) / "best"
            shutil.copytree(p, dest)
            for f in p.iterdir():
                assert sha(f) == sha(dest / f.name)
            moved = p.with_name("aux-staging")
            p.rename(moved)
            p.symlink_to(dest, target_is_directory=True)
            assert (p / "model.safetensors").is_file()
            shutil.rmtree(moved)

    def diskroom():
        while shutil.disk_usage(out).free < 6.5 * 2**30:
            status("waiting_for_disk")
            time.sleep(30)

    def save():
        if shutil.disk_usage(runtime).free < 11 * 2**30:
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
            metrics["complete"]
            and metrics["tasks"] == c["dev_tasks"]
            and metrics["task_source_sha256"] == c["dev_sha256"]
            and metrics["search_order"] == ws.settings()
            and metrics["greedy"]
        )
        record = {
            "step": state["step"],
            "cursor": state["cursor"],
            "online": metrics,
            "final": state["cursor"] == len(order),
        }
        dump(d / "evaluation.json", record)
        score = (metrics["success_rate"], metrics["mean_reward"])
        if score > best_score:
            new = out / "best-writing"
            previous = out / "best-previous"
            if new.exists():
                shutil.rmtree(new)
            diskroom()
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
        while state["cursor"] < len(order):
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
                        str(impl / "collect.py"),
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
            ) == c["group_size"] * len(rs["item_ids"])
            rs["search_order"] = ws.settings()
            assert rs["cursor_end"] == min(
                state["cursor"] + c["tasks_per_update"], len(order)
            )
            status("teacher_scoring_and_update")
            metrics = update(
                student,
                teacher,
                *(() if opd else (reference,)),
                opt,
                episodes,
                c,
                state["step"] + 1,
                total,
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
        assert sum(x["trajectories"] for x in all_rows) == c["expected_trajectories"]
        assert all(x["parameters_changed"] for x in all_rows)
        final = out / "final"
        if not final.exists():
            writing = out / "final-writing"
            if writing.exists():
                shutil.rmtree(writing)
            if (
                json.loads((out / "best_metrics.json").read_text())["step"]
                == state["step"]
            ):
                shutil.copytree(out / "best", writing, copy_function=os.link)
            else:
                diskroom()
                shutil.copytree(policy, writing)
            if not (writing / "evaluation.json").exists():
                shutil.copyfile(
                    out / ("dev-tasks-" + str(len(order))) / "evaluation.json",
                    writing / "evaluation.json",
                )
            writing.rename(final)
            syncdir(out)
        assert (final / "model.safetensors").stat().st_size > 3000000000
        dump(
            out / "finished.json",
            {
                "complete": True,
                "step": state["step"],
                "covered_tasks": len(train),
                "task_exposures": state["cursor"],
                "trajectories": sum(x["trajectories"] for x in all_rows),
                "started": state["started"],
                "finished": time.time(),
                "best_score": best_score,
            },
        )
        status("finished")
        # Retain latest full weights and best model; remove only this run's completed optimizer state.
        statefile.unlink(missing_ok=True)
        shutil.rmtree(scratch)
    except BaseException as e:
        status("failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
