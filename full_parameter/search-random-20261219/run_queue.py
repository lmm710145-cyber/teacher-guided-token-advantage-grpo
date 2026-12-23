import os as _os, sys as _sys
import sys, os, json, fcntl, subprocess, time, statistics, hashlib, shutil
from pathlib import Path as P

out = P(__file__).resolve().parent
root = out.parent
lock = (out / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
student = out / "student"
teacher = out / "teacher"
teacher.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(x, indent=2) + "\n")
    t.replace(p)


started = time.time()


def status(state, **kwargs):
    write(
        out / "status.json",
        dict(
            state=state, pid=os.getpid(), started=started, updated=time.time(), **kwargs
        ),
    )


def run(cmd, seed, log):
    with log.open("ab") as f:
        subprocess.run(
            list(map(str, cmd)),
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "WEBSHOP_SEARCH_ORDER": "shuffled",
                "WEBSHOP_SEARCH_SEED": str(seed),
                "WEBSHOP_SEARCH_EPOCH": "0",
            },
        )


def check(metrics, seed):
    assert metrics["search_order"] == dict(
        mode="shuffled", seed=seed, epoch=0, version="page-sha256-v1"
    )
    assert (
        metrics["complete"]
        and metrics["tasks"] == 413
        and metrics["task_source_sha256"] == cfg["dev_sha256"]
        and metrics["greedy"]
    )
    assert metrics["search_pages"] > 0


try:
    cfg = read(root / "mixed8-20261216/token64-webshop-1.7B/config.json")
    ckpt = P(cfg["teacher_checkpoint"])
    assert (
        ckpt.name == "checkpoint-epoch-3"
        and read(ckpt.parent / "best_metrics.json")["step"] == 96
    )
    assert (out / "check.log").read_text().strip().endswith("PASS")
    if not (student / "finished.json").exists():
        status("sft", job="student")
        cmd = [sys.executable, "-u", root / "train_quarter.py", "--out", student]
        if (student / "checkpoint-step-0").exists():
            cmd.append("--resume")
        run(cmd, 42, out / "student.log")
    assert read(student / "finished.json")["steps"] == 32
    for step in (0, 8, 16, 24, 32):
        ev = read(student / f"checkpoint-step-{step}/evaluation.json")
        check(ev["online"], 42)
        assert ev["offline"]["trajectories"] == 391
    status("verifying_teacher")
    for f, h in cfg["model_hashes"].items():
        if P(f).parent == ckpt:
            with open(f, "rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == h
    stats = []
    for seed in [42, 43, 44, 45, 46]:
        dest = teacher / f"dev-seed-{seed}"
        status("teacher_dev", seed=seed, completed_seeds=len(stats))
        if not (dest / "summary.json").exists():
            run(
                [
                    _os.environ.get("VLLM_PYTHON", _sys.executable),
                    "-u",
                    root / "evaluate_fast.py",
                    "--checkpoint",
                    ckpt,
                    "--size",
                    "4B",
                    "--env",
                    "webshop",
                    "--out",
                    dest,
                ],
                seed,
                teacher / f"seed-{seed}.log",
            )
        ev = read(dest / "summary.json")
        check(ev, seed)
        rows = read(dest / "task_results.json")
        assert (
            len(set(x["item_id"] for x in rows)) == len(rows) == 413
            and sum(x["success"] for x in rows) == ev["successes"]
        )
        stats.append(
            dict(
                seed=seed,
                **{
                    k: ev[k]
                    for k in [
                        "successes",
                        "tasks",
                        "success_rate",
                        "mean_reward",
                        "seconds",
                        "first_item_clicks",
                        "product_clicks",
                        "search_pages",
                    ]
                },
            )
        )
        write(
            teacher / "aggregate.json",
            dict(
                teacher=str(ckpt),
                runs=stats,
                mean=statistics.mean(x["success_rate"] for x in stats),
                sd=statistics.stdev(x["success_rate"] for x in stats)
                if len(stats) > 1
                else None,
            ),
        )
    write(
        teacher / "finished.json", dict(complete=True, seeds=5, completed=time.time())
    )
    status("finished", elapsed=time.time() - started)
except Exception as exc:
    status("failed", reason=repr(exc))
    raise
