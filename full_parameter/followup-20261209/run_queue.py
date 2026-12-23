import os as _os, sys as _sys
import fcntl, json, os, subprocess, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parent
lock = (out / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def dump(name, data):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(data, indent=2) + "\n")
    t.replace(p)


vp = _os.environ.get("VLLM_PYTHON", _sys.executable)
tp = _os.environ.get("TRAIN_PYTHON", _sys.executable)
jobs = []


def evaluation(env, size, epoch, step):
    for split, k in [("test", 1), ("dev", 5)]:
        name = f"{env}-{size}-step{step}-{split}"
        jobs.append(
            {
                "name": name,
                "kind": "evaluation",
                "output": str(out / name),
                "command": [
                    vp,
                    "-u",
                    str(root / "evaluate_passk.py"),
                    "--checkpoint",
                    str(
                        root
                        / "runs"
                        / f"{env}-Qwen3-{size}"
                        / f"checkpoint-epoch-{epoch}"
                    ),
                    "--size",
                    size,
                    "--env",
                    env,
                    "--split",
                    split,
                    "--attempts",
                    str(k),
                    "--out",
                    str(out / name),
                ],
            }
        )


evaluation("alfworld", "4B", 2, 24)
evaluation("webshop", "4B", 3, 96)
name = "webshop-1.7B-fresh-one-epoch"
jobs.append(
    {
        "name": name,
        "kind": "training",
        "output": str(out / name),
        "command": [tp, "-u", str(root / "train_quarter.py"), "--out", str(out / name)],
    }
)
evaluation("alfworld", "1.7B", 1, 12)
dump(
    "plan.json",
    {
        "jobs": jobs,
        "temperature": 0.7,
        "top_p": 0.9,
        "dev_attempts": 5,
        "test_attempts": 1,
        "early_stop_per_task": True,
        "training_dev": "greedy full 413 tasks",
        "training_milestones": [0, 0.25, 0.5, 0.75, 1],
        "train_steps": [0, 8, 16, 24, 32],
    },
)
started = time.time()
completed = []
for i, job in enumerate(jobs):
    marker = Path(job["output"]) / (
        "summary.json" if job["kind"] == "evaluation" else "finished.json"
    )
    if marker.exists():
        completed.append(job["name"])
        continue
    dump(
        "status.json",
        {
            "state": "running",
            "job": job["name"],
            "index": i,
            "total_jobs": len(jobs),
            "completed": completed,
            "started": started,
            "job_started": time.time(),
            "pid": os.getpid(),
        },
    )
    with (out / (job["name"] + ".log")).open("a") as log:
        proc = subprocess.run(
            job["command"],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
        )
    if proc.returncode or not marker.exists():
        dump(
            "status.json",
            {
                "state": "failed",
                "job": job["name"],
                "exit_code": proc.returncode,
                "completed": completed,
                "started": started,
            },
        )
        raise SystemExit(1)
    completed.append(job["name"])
dump(
    "status.json",
    {
        "state": "finished",
        "completed": completed,
        "started": started,
        "finished": time.time(),
        "seconds": time.time() - started,
    },
)
