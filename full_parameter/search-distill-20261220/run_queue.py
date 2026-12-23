import os, json, sys, time, subprocess, fcntl, hashlib, shutil, tempfile
from pathlib import Path as P

out = P(__file__).resolve().parent
root = out.parent
lock = (out / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def read(p):
    return json.loads(p.read_text())


def dump(name, x):
    p = out / name
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, indent=2) + "\n")
    t.replace(p)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def status(state, **kw):
    dump(
        "status.json",
        dict(
            state=state,
            started=started,
            updated=time.time(),
            pid=os.getpid(),
            completed=completed,
            **kw,
        ),
    )


def link(path, target):
    tmp = path.with_name(path.name + ".new")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target, target_is_directory=True)
    tmp.replace(path)


def keep_opd():
    first = out / "opd"
    second = out / "opd-plus3"

    def score(d):
        m = read(d / "best_metrics.json")["online"]
        return m["success_rate"], m["mean_reward"]

    best = max([first, second], key=score)
    link(out / "opd-best", (best / "best").resolve())
    link(out / "opd-final", second / "final")
    # Only intermediate phase-1 exports may move to tmpfs, with a verified copy and working link.
    for p in [first / "best", first / "final"]:
        if p.is_symlink() or (out / "opd-best").samefile(p):
            continue
        if shutil.disk_usage(out).free > 17 * 2**30:
            break
        tmp = P(tempfile.mkdtemp(prefix="agent-ws-opd-stage1-", dir="/tmp")) / p.name
        shutil.copytree(p, tmp)
        for f in p.iterdir():
            assert digest(f) == digest(tmp / f.name)
        old = p.with_name(p.name + "-moving")
        p.rename(old)
        link(p, tmp)
        assert (p / "model.safetensors").is_file()
        shutil.rmtree(old)


started = time.time()
completed = []
os.environ.update(
    WEBSHOP_SEARCH_ORDER="shuffled",
    WEBSHOP_SEARCH_SEED="42",
    WEBSHOP_SEARCH_EPOCH="0",
    OMP_NUM_THREADS="1",
    PYTORCH_ALLOC_CONF="expandable_segments:True",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)
try:
    status("starting")
    while True:
        todo = [j for j in read(out / "plan.json")["jobs"] if j not in completed]
        if not todo:
            break
        name = todo[0]
        d = out / name
        c = read(d / "config.json")
        if not (d / "finished.json").exists():
            if name == "opd-plus3":
                assert read(out / "opd/finished.json")["step"] == 73
                assert read(P(c["baseline_evaluation_path"]))["final"]
                path = P(c["parent_checkpoint"]) / "model.safetensors"
                if str(path) not in c["model_hashes"]:
                    c["model_hashes"][str(path)] = digest(path)
                    dump(name + "/config.json", c)
            for attempt in range(2):
                status("running", run=name, attempt=attempt)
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
                    ).returncode
                if ret == 0 and (d / "finished.json").exists():
                    break
                if attempt == 0 and (P(c["scratch"]) / "training_state.pt").exists():
                    time.sleep(20)
                    continue
                raise RuntimeError(f"{name} exited {ret}")
        f = read(d / "finished.json")
        assert (
            f["complete"]
            and f["step"] == c["expected_updates"]
            and f["trajectories"] == c["expected_trajectories"]
            and f["covered_tasks"] == 2311
        )
        assert (d / "best/model.safetensors").is_file() and (
            d / "final/model.safetensors"
        ).is_file()
        if name == "opd-plus3":
            keep_opd()
        completed.append(name)
    status("finished", finished=time.time())
except BaseException as exc:
    status("failed", error=repr(exc))
    raise
