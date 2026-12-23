import os as _os, sys as _sys
import os, sys, json, hashlib, time, fcntl, subprocess, shutil
from pathlib import Path as P

base = P(__file__).resolve().parent
root = base.parent
sys.path.insert(0, str(root))
from passk_state import Attempts
import webshop_search as ws

os.environ.update(
    WEBSHOP_SEARCH_ORDER="shuffled",
    WEBSHOP_SEARCH_SEED="42",
    WEBSHOP_SEARCH_EPOCH="0",
    OMP_NUM_THREADS="1",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    PYTORCH_ALLOC_CONF="expandable_segments:True",
)
lock = (base / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2) + "\n")
    t.replace(p)


started = time.time()


def status(state, **kw):
    write(
        base / "status.json",
        dict(state=state, started=started, updated=time.time(), pid=os.getpid(), **kw),
    )


def run(cmd, log, **env):
    with log.open("ab") as f:
        return subprocess.run(
            list(map(str, cmd)),
            cwd=root,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, **env},
        ).returncode


sft = root / "search-more-20261219"
job = base / "webshop-1.7B"
dest = base / "dev-pass5"
cfg = read(job / "config.json")
ck = P(cfg["parent_checkpoint"])
data = root.parent / "autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42/webshop"
vp = _os.environ.get("VLLM_PYTHON", _sys.executable)


def validate_inputs():
    assert (
        ck
        == P(read(base / "plan.json")["checkpoint"])
        == P(cfg["reference_checkpoint"])
    )
    assert (
        read(ck / "evaluation.json")["step"] == 96
        and read(ck / "evaluation.json")["online"]["search_order"]
        == ws.settings()
        == cfg["search_order"]
    )
    assert sha(ck / "model.safetensors") == cfg["sft_weights_sha256"]
    for split, n in [("train", 2311), ("dev", 413)]:
        p = data / f"rl_{split}.jsonl"
        assert sha(p) == cfg[split + "_sha256"]
        ids = [
            json.loads(x)["item_id"] for x in p.read_text().splitlines() if x.strip()
        ]
        assert len(set(ids)) == len(ids) == n
        if split == "train":
            train = set(ids)
        else:
            assert not train.intersection(ids)
    return ids


def validate_metrics(ids):
    a = read(dest / "summary.json")
    assert a["complete"] and a["tasks"] == a["completed"] == 413 and a["attempts"] == 5
    assert (
        a["search_order"] == ws.settings()
        and a["task_source_sha256"] == cfg["dev_sha256"]
    )
    assert a["item_ids"] == ids and a["checkpoint"] == str(ck) and a["split"] == "dev"
    assert (a["temperature"], a["top_p"], a["top_k"]) == (0.7, 0.9, -1)
    records = read(dest / "task_results.json")
    assert all(ids[r["task_index"]] == r["item_id"] for r in records)
    m = Attempts(413, 5, records).metrics()
    assert all(a[k] == v for k, v in m.items()) and 0 <= m["pass@1"] <= m["pass@5"] <= 1
    write(base / "pass-results.json", m)


def wait_for_gpu():
    while (
        not (sft / "teacher/finished.json").exists()
        or read(sft / "status.json")["state"] != "finished"
    ):
        a = read(sft / "teacher/status.json")
        status(
            "waiting_for_4B_sft",
            teacher_state=a["state"],
            teacher_step=a["step"],
            teacher_total=96,
        )
        time.sleep(15)
    assert read(sft / "teacher/finished.json")["steps"] == 96
    while True:
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        ).strip()
        disk = shutil.disk_usage(base).free / 2**30
        shm = shutil.disk_usage("/dev/shm").free / 2**30
        if not active and disk > 7.5 and shm > 27:
            break
        status(
            "waiting_for_resources", active_gpu=bool(active), disk_gib=disk, shm_gib=shm
        )
        time.sleep(15)


def train():
    runtime = P(cfg["runtime"])
    for attempt in range(3):
        resume = (runtime / "training_state.pt").is_file()
        status("grpo", retry=attempt, resume=resume)
        logs = [job / "run.log", job / "rollout.log"]
        offsets = {p: p.stat().st_size if p.exists() else 0 for p in logs}
        cmd = [
            sys.executable,
            "-u",
            base / "train.py",
            "--config",
            job / "config.json",
        ] + (["--resume"] if resume else [])
        rc = run(
            cmd,
            logs[0],
            GRPO_VLLM_GPU_FRACTION=str(0.75 - 0.05 * attempt),
            GRPO_VLLM_BATCHED_TOKENS="4096",
        )
        if not rc and (job / "finished.json").is_file():
            return
        err = b""
        for p, start in offsets.items():
            if p.exists():
                with p.open("rb") as f:
                    f.seek(max(start, p.stat().st_size - 65536))
                    err += f.read()
        if attempt == 2 or not (
            b"CUDA out of memory" in err or b"Free memory on device" in err
        ):
            raise RuntimeError(f"GRPO exit {rc}, inspect run.log and rollout.log")
        time.sleep(15)


if __name__ == "__main__":
    if "--check" in sys.argv:
        print("preflight", len(validate_inputs()), "tasks, sha256 OK", ws.settings())
        sys.exit()
    try:
        status("checking_inputs")
        ids = validate_inputs()
        wait_for_gpu()
        status("dev_passk")
        if not (dest / "summary.json").is_file():
            rc = run(
                [
                    vp,
                    "-u",
                    root / "evaluate_passk.py",
                    "--checkpoint",
                    ck,
                    "--size",
                    "1.7B",
                    "--env",
                    "webshop",
                    "--split",
                    "dev",
                    "--tasks-file",
                    data / "rl_dev.jsonl",
                    "--out",
                    dest,
                    "--attempts",
                    "5",
                ],
                base / "passk.log",
            )
            if rc:
                raise RuntimeError(f"passk exit {rc}")
        validate_metrics(ids)
        if not (job / "finished.json").is_file():
            train()
        assert read(job / "coverage.json")["unique_tasks"] == 2311
        assert read(job / "dev-tasks-2311/evaluation.json")["final"]
        status("finished", finished=time.time())
    except Exception as e:
        status("failed", error=repr(e))
        raise
