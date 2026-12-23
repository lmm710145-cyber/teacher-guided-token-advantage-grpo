import os as _os, sys as _sys
import subprocess, os, time, json, shutil
from pathlib import Path as P

d = P(__file__).resolve().parent


def run(cmd, log):
    with (d / log).open("ab") as f:
        return subprocess.Popen(
            cmd,
            cwd=d.parent,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )


assert not subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
assert (
    shutil.disk_usage(d).free > 7.8 * 2**30
    and shutil.disk_usage("/dev/shm").free > 30 * 2**30
)
q = run(
    [_os.environ.get("TRAIN_PYTHON", _sys.executable), "-u", str(d / "run_queue.py")],
    "launcher.log",
)
time.sleep(0.8)
assert q.poll() is None and json.loads((d / "status.json").read_text())["pid"] == q.pid
(d / "queue.pid").write_text(str(q.pid) + "\n")
g = run(
    ["/usr/bin/python3", "-u", str(d / "disk_guard.py"), str(q.pid)], "disk-guard.log"
)
time.sleep(0.5)
print(q.pid, g.pid, g.poll())
