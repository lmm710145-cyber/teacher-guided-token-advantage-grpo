import os as _os, sys as _sys
import fcntl, json, os, subprocess, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
lock = (ROOT / "queue.lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
plan = json.loads((ROOT / "experiment-plan.json").read_text())
jobs = [(j["model"], j["dataset"], j["micro_batch"]) for j in plan["jobs"]]
status = {
    "version": "v2-fp32-master-vllm",
    "pid": os.getpid(),
    "started": time.time(),
    "jobs": [
        {"size": s, "dataset": d, "micro_batch": m, "state": "queued"}
        for s, d, m in jobs
    ],
}


def save():
    p = ROOT / "queue-status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2))
    tmp.replace(p)


save()
for i, (size, env, micro) in enumerate(jobs):
    assert (ROOT / f"{env}-ready.json").exists()
    out = ROOT / "runs" / f"{env}-Qwen3-{size}"
    if (out / "finished.json").exists():
        status["jobs"][i]["state"] = "finished"
        save()
        continue
    status["jobs"][i].update(state="running", started=time.time())
    save()
    cmd = [
        _os.environ.get("TRAIN_PYTHON", _sys.executable),
        "-u",
        str(ROOT / "train.py"),
        "--size",
        size,
        "--env",
        env,
        "--micro",
        str(micro),
    ]
    if (out / "latest/training_state.pt").exists():
        cmd.append("--resume")
    with (ROOT / f"train-{env}-{size}-v2.log").open("a") as log:
        child = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                "OMP_NUM_THREADS": "8",
                "SFT_CPU_THREADS": "8",
                "TOKENIZERS_PARALLELISM": "false",
            },
        )
        status["jobs"][i]["pid"] = child.pid
        save()
        code = child.wait()
    status["jobs"][i].update(
        state="finished" if code == 0 else "failed", exit_code=code, ended=time.time()
    )
    save()
    if code:
        raise SystemExit(code)
status["finished"] = time.time()
save()
