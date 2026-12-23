from pathlib import Path as P
import fcntl, json, os, sys, subprocess, time, shutil

d = P(__file__).resolve().parent
root = d.parent
lock = (d / "queue.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
started = time.time()
completed = []


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2) + "\n")
    tmp.replace(p)


def status(state, **kw):
    write(
        d / "status.json",
        dict(
            state=state,
            pid=os.getpid(),
            started=started,
            updated=time.time(),
            completed=completed,
            **kw,
        ),
    )


plan = read(d / "plan.json")
prev = root / plan["previous_queue"]
env = {
    **os.environ,
    "WEBSHOP_SEARCH_SEED": "42",
    "WEBSHOP_SEARCH_ORDER": "shuffled",
    "WEBSHOP_SEARCH_EPOCH": "0",
    "OMP_NUM_THREADS": "1",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
}


def prior_active():
    with (prev / "queue.lock").open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def waiting(name):
    while True:
        if prior_active():
            st = read(prev / "token64/status.json")
            status(
                "waiting_for_control",
                next_job=name,
                control_step=st["step"],
                control_total=578,
                control_state=st["state"],
            )
        else:
            apps = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).splitlines()

            # The file manager may hold a small graphics context after login.
            def desktop(line):
                fields = [v.strip() for v in line.split(",")]
                return (
                    len(fields) == 3
                    and fields[1] == "/usr/bin/nautilus"
                    and fields[2].isdigit()
                    and int(fields[2]) <= 128
                )

            busy = any(line.strip() and not desktop(line) for line in apps)
            if (
                not busy
                and shutil.disk_usage("/dev/shm").free > 31 * 2**30
                and shutil.disk_usage(d).free > 12 * 2**30
            ):
                return
            status(
                "waiting_for_resources",
                next_job=name,
                gpu_in_use=bool(busy),
                free_GiB=shutil.disk_usage(d).free / 2**30,
                shm_GiB=shutil.disk_usage("/dev/shm").free / 2**30,
            )
        time.sleep(20)


def summarize():
    report = []
    for j in completed:
        p = d / j
        m = read(p / "best_metrics.json")
        v = read(p / "final/evaluation.json")
        report.append(
            dict(
                job=j,
                token_grpo=plan["token_then_trajectory"][j],
                best_step=m["step"],
                best_success=m["online"]["success_rate"],
                best_mean_reward=m["online"]["mean_reward"],
                final_success=v["online"]["success_rate"],
                final_mean_reward=v["online"]["mean_reward"],
                budget=read(p / "budget.json"),
            )
        )
    write(d / "comparison.json", report)


try:
    status("checking")
    assert (d / "validation.log").read_text().strip().endswith("PASS")
    assert "verified:" in (d / "archive-check.log").read_text()
    for name in plan["jobs"]:
        p = d / name
        c = read(p / "config.json")
        if not (p / "finished.json").exists():
            for attempt in range(3):
                waiting(name)
                status(
                    "running",
                    run=name,
                    token_grpo=plan["token_then_trajectory"][name],
                    attempt=attempt,
                )
                with (p / "run.log").open("a") as log:
                    rc = subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            str(d / "train.py"),
                            "--config",
                            str(p / "config.json"),
                        ],
                        cwd=root,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                    ).returncode
                if not rc and (p / "finished.json").exists():
                    break
                if attempt == 2 or not ((p / "runtime") / "training_state.pt").exists():
                    raise RuntimeError(f"{name}: exit {rc}")
                time.sleep(25)
        b = read(p / "budget.json")
        assert (b["updates"], b["trajectories"], b["dev_evals"], b["tasks"]) == (
            578,
            18488,
            19,
            2311,
        )
        completed.append(name)
        summarize()
    status("finished", finished=time.time())
except BaseException as exc:
    status("failed", reason=repr(exc))
    raise
