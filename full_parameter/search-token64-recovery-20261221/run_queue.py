import json, os, sys, time, subprocess, fcntl
from pathlib import Path as P

base = P(__file__).resolve().parent
out = base / "token64"
lock = (base / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def read(p):
    return json.loads(p.read_text())


started = time.time()


def status(state, **extra):
    t = base / "status.tmp"
    t.write_text(
        json.dumps(
            dict(
                state=state,
                run="token64",
                pid=os.getpid(),
                started=started,
                updated=time.time(),
                **extra,
            ),
            indent=2,
        )
    )
    t.replace(base / "status.json")


status("starting")
os.environ.update(
    WEBSHOP_SEARCH_ORDER="shuffled",
    WEBSHOP_SEARCH_SEED="42",
    WEBSHOP_SEARCH_EPOCH="0",
    OMP_NUM_THREADS="1",
    PYTORCH_ALLOC_CONF="expandable_segments:True",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)
try:
    for i in range(2):
        status("running", attempt=i)
        with (out / "run.log").open("a") as f:
            rc = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(base / "train.py"),
                    "--config",
                    str(out / "config.json"),
                ],
                cwd=base.parent,
                stdout=f,
                stderr=subprocess.STDOUT,
            ).returncode
        if not rc:
            break
        if (
            i
            or not (
                P(read(out / "config.json")["scratch"]) / "training_state.pt"
            ).exists()
        ):
            raise RuntimeError("Training exit " + str(rc))
        time.sleep(20)
    assert read(out / "finished.json")["step"] == 578
    assert (out / "final/model.safetensors").exists() and (
        out / "best/model.safetensors"
    ).exists()
    status("finished")
except BaseException as exc:
    status("failed", reason=repr(exc))
    raise
