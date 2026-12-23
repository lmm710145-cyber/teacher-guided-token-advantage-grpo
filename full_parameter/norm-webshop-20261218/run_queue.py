import os, json, sys, time, subprocess, fcntl, hashlib
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parent
lock = (out / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def dump(name, x):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2) + "\n")
    t.replace(p)


started = time.time()
completed = []
for name in json.loads((out / "plan.json").read_text())["jobs"]:
    d = out / name
    if (d / "finished.json").exists():
        completed.append(name)
        continue
    for attempt in range(2):
        dump(
            "status.json",
            dict(
                state="running",
                run=name,
                completed=completed,
                started=started,
                pid=os.getpid(),
                attempt=attempt,
            ),
        )
        with (d / "run.log").open("a") as log:
            ret = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(out / "train.py"),
                    "--config",
                    str(d / "config.json"),
                ],
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                },
            ).returncode
        if ret == 0 and (d / "finished.json").exists():
            break
        if attempt == 0 and (d / "runtime/training_state.pt").exists():
            time.sleep(20)
            continue
        dump(
            "status.json",
            dict(
                state="failed",
                run=name,
                completed=completed,
                returncode=ret,
                failed_at=time.time(),
            ),
        )
        raise SystemExit(1)
    completed.append(name)
dump(
    "status.json",
    dict(state="finished", completed=completed, started=started, finished=time.time()),
)
