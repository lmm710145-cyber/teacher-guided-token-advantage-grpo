import os as _os, sys as _sys
import fcntl, json, os, subprocess, time
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
lock = (out / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def dump(name, data):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(data, indent=2) + "\n")
    t.replace(p)


checkpoint = root / "followup-20261209/webshop-1.7B-fresh-one-epoch/checkpoint-step-16"
assert json.loads((checkpoint / "milestone.json").read_text())["step"] == 16
jobs = []
for split, k in [("test", 1), ("dev", 5)]:
    jobs.append(
        {
            "split": split,
            "attempts": k,
            "command": [
                _os.environ.get("VLLM_PYTHON", _sys.executable),
                "-u",
                str(root / "evaluate_passk.py"),
                "--checkpoint",
                str(checkpoint),
                "--size",
                "1.7B",
                "--env",
                "webshop",
                "--split",
                split,
                "--attempts",
                str(k),
                "--out",
                str(out / split),
            ],
        }
    )
dump(
    "plan.json",
    {
        "checkpoint": str(checkpoint),
        "step": 16,
        "epoch": 0.5,
        "tasks_per_split": 413,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": -1,
        "early_stop_on_success": True,
        "jobs": jobs,
    },
)
started = time.time()
completed = []
for job in jobs:
    marker = out / job["split"] / "summary.json"
    if marker.exists():
        assert json.loads(marker.read_text())["complete"]
        completed.append(job["split"])
        continue
    dump(
        "status.json",
        {
            "state": "running",
            "split": job["split"],
            "completed": completed,
            "started": started,
            "pid": os.getpid(),
        },
    )
    with (out / (job["split"] + ".log")).open("a") as log:
        proc = subprocess.run(
            job["command"],
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            },
        )
    if proc.returncode or not marker.exists():
        dump(
            "status.json",
            {
                "state": "failed",
                "split": job["split"],
                "returncode": proc.returncode,
                "completed": completed,
            },
        )
        raise SystemExit(1)
    assert json.loads(marker.read_text())["complete"]
    completed.append(job["split"])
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
