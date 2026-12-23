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


jobs = ["webshop-1.7B", "alfworld-1.7B"]
python = _os.environ.get("TRAIN_PYTHON", _sys.executable)
started = time.time()
completed = []
dump(
    "eta.json",
    {
        "state": "running",
        "estimated_at": started,
        "remaining_hours_range": [16, 21],
        "finish_epoch_range": [started + 16 * 3600, started + 21 * 3600],
        "basis": "Recovery estimate from 215 completed WebShop tasks and prior ALFWorld timings; interrupted time excluded",
    },
)
for name in jobs:
    run = out / name
    if (run / "finished.json").exists():
        completed.append(name)
        continue
    c = json.loads((run / "config.json").read_text())
    for attempt in range(3):
        resume = (Path(c["runtime"]) / "training_state.pt").exists()
        dump(
            "status.json",
            {
                "state": "running",
                "run": name,
                "completed": completed,
                "started": started,
                "pid": os.getpid(),
                "resuming_runtime": resume,
                "retry": attempt,
            },
        )
        log_paths = [run / "run.log", run / "rollout.log"]
        offsets = {p: p.stat().st_size if p.exists() else 0 for p in log_paths}
        with (run / "run.log").open("a") as log:
            command = [
                python,
                "-u",
                str(root / "train_grpo_traversal.py"),
                "--config",
                str(run / "config.json"),
            ] + (["--resume"] if resume else [])
            proc = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                    "GRPO_VLLM_GPU_FRACTION": str(0.75 - 0.05 * attempt),
                    "GRPO_VLLM_BATCHED_TOKENS": "4096",
                },
            )
        if proc.returncode == 0 and (run / "finished.json").exists():
            break
        recent = ""
        for p in log_paths:
            if p.exists():
                with p.open() as stream:
                    stream.seek(offsets[p])
                    recent += stream.read()
        oom = (
            "CUDA out of memory" in recent
            or "Free memory on device" in recent
            and "less than desired GPU memory utilization" in recent
        )
        if oom and attempt < 2 and (Path(c["runtime"]) / "training_state.pt").exists():
            dump(
                "status.json",
                {
                    "state": "retrying_after_oom",
                    "run": name,
                    "retry": attempt + 1,
                    "completed": completed,
                    "started": started,
                },
            )
            time.sleep(15)
            continue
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
        dump(
            "eta.json",
            {
                "state": "failed",
                "run": name,
                "failed_at": time.time(),
                "finish_estimate_valid": False,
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
dump("eta.json", {"state": "finished", "finished": time.time(), "remaining_seconds": 0})
