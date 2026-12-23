import os as _os, sys as _sys

"""External, single-queue guard. Does not touch model data, modify training, or manage other jobs."""
from pathlib import Path
import fcntl, time, os, sys, json, shutil, signal, subprocess, tempfile

BASE = Path(__file__).resolve().parent
QUEUE = BASE / "run_queue.py"
PYTHON = _os.environ.get("TRAIN_PYTHON", _sys.executable)
GIB = 2**30
LOW, HIGH = 0.9, 1.12


def decision(free, paused):
    if paused:
        return "resume" if free >= HIGH else "wait"
    return "pause" if free < LOW else "run"


def identity(pid, script):
    p = Path("/proc") / str(pid)
    try:
        stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z" or p.stat().st_uid != os.getuid():
            return None
        if os.getsid(pid) != pid or os.getpgid(pid) != pid:
            return None
        if os.fsencode(script) not in (p / "cmdline").read_bytes().split(b"\0"):
            return None
        return (pid, stat[19])
    except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError):
        return None


def notify_group(key, script, sig):
    if not key or identity(key[0], script) != key:
        return False
    try:
        os.killpg(key[0], sig)
    except ProcessLookupError:
        return False
    return True


def atomic(p, data):
    tmp = p.with_suffix(".guard-tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(p)


def offsets():
    return {
        p: p.stat().st_size
        for pattern in [
            "launcher.log",
            "*/run.log",
            "*/evaluation.log",
            "*/rollout.log",
        ]
        for p in BASE.glob(pattern)
    }


def has_disk_error(start):
    for path, end in offsets().items():
        if end <= start.get(path, 0):
            continue
        with path.open("rb") as f:
            f.seek(max(start.get(path, 0), end - 65536))
            text = f.read()
        if (
            b"No space left on device" in text
            or b"[Errno 28]" in text
            or b"Low disk: retaining prior checkpoint" in text
        ):
            return True
    return False


def queue_idle():
    with (BASE / "queue.lock").open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def main():
    singleton = (BASE / "disk-guard.lock").open("a")
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pid = int(sys.argv[1])
    key = identity(pid, QUEUE)
    if not key:
        raise SystemExit("No matching isolated queue process")
    work = Path(tempfile.mkdtemp(prefix="mixed8-space-monitor-", dir="/tmp"))
    attempts = 0
    paused = False
    last = 0
    child = None

    def report(state, critical=True):
        nonlocal last
        data = dict(
            time=time.time(),
            state=state,
            guard_pid=os.getpid(),
            queue_pid=pid,
            free_GiB=round(shutil.disk_usage(BASE).free / GIB, 3),
            pause_below_GiB=LOW,
            resume_at_GiB=HIGH,
            monitor_dir=str(work),
            restarts=attempts,
        )
        for dest in [work / "status.json", BASE / "disk-guard.json"]:
            try:
                atomic(dest, data)
            except OSError:
                pass
        if critical:
            for eventfile in [work / "events.jsonl", BASE / "disk-events.jsonl"]:
                try:
                    with eventfile.open("a") as f:
                        f.write(json.dumps(data) + "\n")
                except OSError:
                    pass
        last = time.monotonic()

    def stop(*args):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    start = offsets()
    report("watching")
    try:
        while True:
            if child:
                child.poll()
            if identity(pid, QUEUE) != key:
                if paused:
                    notify_group(key, QUEUE, signal.SIGCONT)
                paused = False
                if all(
                    (BASE / name / "finished.json").exists()
                    for name in json.loads((BASE / "plan.json").read_text())["jobs"]
                ):
                    report("completed")
                    return
                if attempts >= 3 or not has_disk_error(start) or not queue_idle():
                    report("queue_exited")
                    return
                report("waiting_after_disk_error")
                while shutil.disk_usage(BASE).free < HIGH * GIB:
                    time.sleep(5)
                time.sleep(15)
                if not queue_idle() or int((BASE / "queue.pid").read_text()) != pid:
                    report("queue_replaced")
                    return
                if shutil.disk_usage(BASE).free < HIGH * GIB:
                    continue
                start = offsets()
                with (BASE / "launcher.log").open("ab", buffering=0) as log:
                    child = subprocess.Popen(
                        [PYTHON, "-u", str(QUEUE)],
                        cwd=BASE.parent,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                pid = child.pid
                key = identity(pid, QUEUE)
                if not key:
                    report("restart_failed")
                    return
                (BASE / "queue.pid").write_text(str(pid) + "\n")
                attempts += 1
                report("restarted_after_disk_error")
            act = decision(shutil.disk_usage(BASE).free / GIB, paused)
            if act == "pause":
                paused = notify_group(key, QUEUE, signal.SIGSTOP)
                if paused:
                    report("paused_low_disk")
            elif act == "resume":
                if notify_group(key, QUEUE, signal.SIGCONT):
                    paused = False
                    report("resumed")
            elif time.monotonic() - last >= 30:
                report("paused_low_disk" if paused else "watching", False)
            time.sleep(1)
    finally:
        if paused:
            notify_group(key, QUEUE, signal.SIGCONT)


if __name__ == "__main__":
    main()
