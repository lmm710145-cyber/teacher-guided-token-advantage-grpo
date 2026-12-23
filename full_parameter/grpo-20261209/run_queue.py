import os as _os, sys as _sys
import fcntl, json, os, subprocess, time
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent
lock = (out / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def dump(name, value):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(value, indent=2) + "\n")
    t.replace(p)


jobs = ["alfworld-4B", "webshop-4B", "alfworld-1.7B", "webshop-1.7B"]
python = _os.environ.get("TRAIN_PYTHON", _sys.executable)
started = time.time()
completed = []
dump(
    "plan.json",
    {
        "runs": jobs,
        "updates_per_run": 32,
        "dev_every_updates": 8,
        "retain": "best dev full HF model only",
        "train_tasks": {"alfworld": 757, "webshop": 2311},
        "groups_per_update": 4,
        "trajectories_per_group": 8,
        "backend": "vLLM rollout subprocess; Transformers full-param update; serialized GPU phases; exact token IDs and raw behavior logprobs",
        "runtime_storage": "/tmp: ephemeral current weights, rollout training data, latest optimizer. Removed after successful run.",
    },
)
for name in jobs:
    run = out / name
    if (run / "finished.json").exists():
        completed.append(name)
        continue
    dump(
        "status.json",
        {
            "state": "running",
            "run": name,
            "completed": completed,
            "started": started,
            "pid": os.getpid(),
        },
    )
    with (run / "run.log").open("a") as log:
        proc = subprocess.run(
            [
                python,
                "-u",
                str(root / "train_grpo_full.py"),
                "--config",
                str(run / "config.json"),
            ]
            + (
                ["--resume", "--reuse-rollout"]
                if (run / "recovery.json").exists()
                and not (run / "recovery-completed.json").exists()
                else []
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
        )
    if proc.returncode or not (run / "finished.json").exists():
        dump(
            "status.json",
            {
                "state": "failed",
                "run": name,
                "returncode": proc.returncode,
                "completed": completed,
                "started": started,
            },
        )
        raise SystemExit(1)
    completed.append(name)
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
