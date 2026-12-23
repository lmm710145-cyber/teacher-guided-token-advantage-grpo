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
    for job in read(out / "plan.json")["jobs"]:
        target = out / job
        if not (target / "finished.json").exists():
            status("sft", job=job)
            run([sys.executable, "-u", out / "trainer.py", job], 42, target / "run.log")
        assert read(target / "finished.json")["steps"] == 96
        for step in range(40, 97, 8) if job == "student" else [32, 64, 96]:
            ev = read(target / f"metrics-step-{step}.json")
            assert ev["offline"]["trajectories"] == 391
            cfg = {
                "dev_sha256": read(target / "config.json")[
                    "online_dev_selection_sha256"
                ]
            }
            check(ev["online"], 42)
        assert (target / "best/evaluation.json").is_file()
    status("finished", elapsed=time.time() - started)
except BaseException as exc:
    status("failed", reason=repr(exc))
    raise
