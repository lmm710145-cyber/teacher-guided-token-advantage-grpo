import os as _os, sys as _sys
import sys, os, json, time, math, shutil, subprocess, fcntl, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import torch
from common import ROOT, DATA, read, dump, sha, tokenizer
import webshop_search as ws
import archive, tempfile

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
    runtime = out / "runtime"
    runtime.mkdir(mode=0o700, exist_ok=True)
    statefile = runtime / "training_state.pt"
    policy = scratch / "policy-current"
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
    plan = json.loads((HERE / "plan.json").read_text())
    assert [c["token_weight"], c["grpo_weight"]] == plan["token_then_trajectory"][
        out.name
    ]
    assert (
        c["group_size"] == 8
        and c["kl_beta"] == 0.01
        and c["method"] == "token64"
        and c["teacher_top_k"] == 64
    )
    assert (
        total == 578
        and len(order) == 2311
        and order == json.loads((HERE / "task-order.json").read_text())
    )
    assert (
        c["expected_trajectories"] == 18488
        and not c["group_filter"]
        and "normalization" not in c
    )
    control = json.loads(Path(plan["control"]).read_text())
    assert {k for k in set(c) | set(control) if c.get(k) != control.get(k)} <= {
        "token_weight",
        "grpo_weight",
        "objective",
        "scratch",
        "checkpointing",
    }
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
            rollback_dir = out / "rolled-back" / str(os.getpid())
            rollback_dir.mkdir(exist_ok=True, parents=True)
            f.rename(rollback_dir / f.name)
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

    def checkpoint(record, won, final):
        status("archiving")
        base = Path(c["parent_checkpoint"])
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            stage = Path(tmp) / "compressed"
            archive.encode(
                base,
                policy,
                stage,
                state["step"],
                c["model_hashes"][str(base / "model.safetensors")],
            )
            dump(stage / "evaluation.json", record)
            archive.commit(out, stage, won, final)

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
        checkpoint(record, score > best_score, record["final"])
        if score > best_score:
            dump(out / "best_metrics.json", record)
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
                state["step"] in (1, 481)
                or state["step"] % c["checkpoint_interval"] == 0
                or state["step"] == total
            ):
                save()
            export()
            dump(out / "updates" / f"{state['step']:06d}.json", metrics)
            status("update_complete")
            if state["step"] == 1:
                for k in [
                    "loss",
                    "reference_kl",
                    "local_rms",
                    "grad_norm_before_clip",
                    "behavior_error_mean",
                ]:
                    assert math.isfinite(metrics[k])
                dump(out / "first-update.json", metrics)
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
        evaluations = [
            json.loads(f.read_text())
            for f in sorted(out.glob("dev-tasks-*/evaluation.json"))
        ]
        assert sorted(x["cursor"] for x in evaluations) == list(
            range(128, 2312, 128)
        ) + [2311]
        assert all(
            x["online"]["search_order"] == c["search_order"]
            and x["online"]["complete"]
            and x["online"]["tasks"] == 413
            for x in evaluations
        )
        assert archive.decode(out / "final")["step"] == 578
        if (out / "best/archive.json").exists():
            assert (
                archive.decode(out / "best")["step"]
                == json.loads((out / "best_metrics.json").read_text())["step"]
            )
        else:
            assert (out / "best").resolve() == Path(c["parent_checkpoint"])
        dump(
            out / "budget.json",
            dict(
                recovery=state.get("recovery"),
                tasks=len(order),
                updates=total,
                trajectories=sum(r["trajectories"] for r in all_rows),
                generated_tokens=sum(r["tokens"] for r in all_rows),
                dev_evals=len(evaluations),
                dev_tasks=413,
                search_order=c["search_order"],
            ),
        )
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
        # Clear this job's optimizer only after validating final and best weights.
        statefile.unlink(missing_ok=True)
        shutil.rmtree(scratch)
    except BaseException as e:
        status("failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
