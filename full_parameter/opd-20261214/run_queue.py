import os as _os, sys as _sys
import os, json, time, subprocess, fcntl
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent
python = _os.environ.get("TRAIN_PYTHON", _sys.executable)
lock = (out / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def dump(name, x):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2) + "\n")
    t.replace(p)


started = time.time()
completed = []
# Commit and validate a real update on BOTH environments before continuing the full runs.
for phase in ["first_update_validation", "training"]:
    for name in ["webshop-1.7B", "alfworld-1.7B"]:
        run = out / name
        if (run / "finished.json").exists():
            if name not in completed:
                completed.append(name)
            continue
        dump(
            "status.json",
            {
                "state": "running",
                "phase": phase,
                "run": name,
                "pid": os.getpid(),
                "started": started,
                "completed": completed,
            },
        )
        cmd = [
            python,
            "-u",
            str(out / "train.py"),
            "--config",
            str(run / "config.json"),
        ]
        if phase == "first_update_validation":
            if (run / "updates/000001.json").exists():
                continue
            cmd += ["--max-updates", "1"]
        with (run / "run.log").open("a") as log:
            ret = subprocess.run(
                cmd,
                cwd=str(root),
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                },
            ).returncode
        if ret:
            dump(
                "status.json",
                {
                    "state": "failed",
                    "phase": phase,
                    "run": name,
                    "returncode": ret,
                    "completed": completed,
                    "failed_at": time.time(),
                },
            )
            raise SystemExit(ret)
        if phase == "training":
            assert (run / "finished.json").exists()
            completed.append(name)
        else:
            result = json.loads((run / "updates/000001.json").read_text())
            assert (
                result["parameters_changed"]
                and (run / "runtime/training_state.pt").exists()
            )
    if phase == "first_update_validation":
        dump(
            "first-update-validation.json",
            {
                "passed": True,
                "checked_at": time.time(),
                "runs": ["webshop-1.7B", "alfworld-1.7B"],
            },
        )
dump(
    "status.json",
    {
        "state": "finished",
        "completed": completed,
        "started": started,
        "finished": time.time(),
    },
)
