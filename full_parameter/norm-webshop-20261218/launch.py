import os as _os, sys as _sys
import json, os, time, hashlib, shutil, subprocess
from pathlib import Path as P

d = P(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


p = d / "token64-normalized"
assert not (p / "finished.json").exists()
assert not subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
).strip()
assert (
    shutil.disk_usage(d).free > 28 * 2**30
    and shutil.disk_usage("/tmp").free > 15 * 2**30
)
assert "Ran 4 tests" in (d / "validation.log").read_text() and (
    d / "validation.log"
).read_text().strip().endswith("OK")
a = read(p / "config.json")
b = read(d.parent / "mixed8-20261216/token64-webshop-1.7B/config.json")
assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {
    "normalization",
    "scratch",
    "objective",
}
assert (
    read(d / "pilot-normalized.json")["local_rms"]
    == read(d / "pilot-raw.json")["local_rms"]
)
for f in ["status.json", "disk-guard.json"]:
    if not (d / f).exists():
        continue
    for key in ["pid", "guard_pid", "queue_pid"]:
        pid = read(d / f).get(key)
        if pid and P(f"/proc/{pid}").exists():
            raise SystemExit("Check existing processes")
manifest = {
    str(f.relative_to(d)): sha(f)
    for f in [*d.glob("*.py"), d / "plan.json", p / "config.json"]
}
if (d / "manifest.json").exists():
    assert manifest == read(d / "manifest.json")
else:
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))


def run(cmd, f):
    with (d / f).open("ab", buffering=0) as stream:
        return subprocess.Popen(
            cmd,
            cwd=d.parent,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


q = run(
    [_os.environ.get("TRAIN_PYTHON", _sys.executable), "-u", str(d / "run_queue.py")],
    "launcher.log",
)
time.sleep(0.6)
assert q.poll() is None and read(d / "status.json")["pid"] == q.pid
(d / "queue.pid").write_text(str(q.pid) + "\n")
guard = run(
    ["/usr/bin/python3", "-u", str(d / "disk_guard.py"), str(q.pid)], "disk-guard.log"
)
time.sleep(0.6)
assert guard.poll() is None
print(read(d / "status.json"), read(d / "disk-guard.json"))
