from pathlib import Path as P
import fcntl, json, os, sys, subprocess, time, shutil, hashlib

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
control = P(plan["control"]).parent
env = {
    **os.environ,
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


def wait(name):
    while True:
        if prior_active():
            st = read(prev / "token025-grpo075/status.json")
            status(
                "waiting_for_webshop",
                next_job=name,
                webshop_step=st["step"],
                webshop_total=578,
                webshop_state=st["state"],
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
            free = shutil.disk_usage(d).free / 2**30
            tmp = shutil.disk_usage("/tmp").free / 2**30
            used = (
                sum(
                    x.stat().st_blocks * 512
                    for x in (d / name).rglob("*")
                    if x.is_file()
                )
                / 2**30
            )
            if not busy and tmp > 9 and free + used >= 28 and free > 14:
                return
            status(
                "waiting_for_resources",
                next_job=name,
                gpu_in_use=bool(busy),
                free_GiB=free,
                tmp_GiB=tmp,
            )
        time.sleep(20)


def summarize():
    report = []
    for p in [control] + [d / j for j in completed]:
        c = read(p / "config.json")
        b = read(p / "best_metrics.json")
        v = read(p / "final/evaluation.json")
        rows = [read(x) for x in sorted((p / "updates").glob("*.json"))]
        assert [k for x in rows for k in x["rollout"]["item_ids"]] == read(
            d / "task-order.json"
        )
        assert len(rows) == 190 and sum(x["trajectories"] for x in rows) == 6056
        assert all(x["trajectories"] == 8 * len(x["rollout"]["item_ids"]) for x in rows)
        assert read(p / "finished.json")["complete"]
        curve = []
        for n in (128, 256, 384, 512, 640, 757):
            e = read(p / f"dev-tasks-{n}/summary.json")
            assert (
                e["task_source_sha256"] == c["dev_sha256"]
                and e["complete"]
                and e["tasks"] == 135
                and e["greedy"]
            )
            curve.append([n, e["successes"]])
        report.append(
            dict(
                job=p.name,
                token_grpo=[c["token_weight"], c["grpo_weight"]],
                best_step=b["step"],
                best_success=b["online"]["success_rate"],
                final_success=v["online"]["success_rate"],
                dev_successes=curve,
                generated_tokens=sum(x["tokens"] for x in rows),
                trajectories=6056,
            )
        )
    write(d / "comparison.json", sorted(report, key=lambda x: -x["token_grpo"][0]))


def verify():
    for f, h in read(d / "manifest.json").items():
        assert hashlib.sha256(P(f).read_bytes()).hexdigest() == h, f


try:
    status("checking")
    assert (d / "validation.log").read_text().strip().endswith("PASS")
    assert "mock flow PASS" in (d / "flow-check.log").read_text()
    verify()
    summarize()
    for name in plan["jobs"]:
        p = d / name
        if not (p / "finished.json").exists():
            for attempt in range(3):
                wait(name)
                verify()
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
                if attempt == 2 or not (p / "runtime/training_state.pt").exists():
                    raise RuntimeError(f"{name}: exit {rc}")
                time.sleep(25)
        b = read(p / "budget.json")
        assert (b["updates"], b["trajectories"], b["dev_evals"], b["tasks"]) == (
            190,
            6056,
            6,
            757,
        )
        completed.append(name)
        summarize()
    status("finished", finished=time.time())
except BaseException as exc:
    status("failed", reason=repr(exc))
    raise
