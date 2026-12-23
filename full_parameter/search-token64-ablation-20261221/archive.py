"""Lossless uint16 residuals against the shared SFT checkpoint. No quantization."""

import os, hashlib, shutil, json, tempfile, subprocess, sys
from pathlib import Path as P
import numpy as np

W = "model.safetensors"
B = 2**21


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(p, obj):
    t = p.with_suffix(".writing")
    t.write_text(json.dumps(obj, indent=2) + "\n")
    t.replace(p)


def encode(base, policy, dest, step, base_hash):
    src = base / W
    current = policy / W
    assert (
        src.stat().st_size == current.stat().st_size and current.stat().st_size % 2 == 0
    )
    n = current.stat().st_size // 2
    dest.mkdir()
    for f in policy.iterdir():
        if f.is_file() and f.name not in (W, "evaluation.json"):
            shutil.copy2(f, dest / f.name)
    x = np.memmap(current, mode="r", dtype="<u2")
    y = np.memmap(src, mode="r", dtype="<u2")
    h = hashlib.sha256()
    with subprocess.Popen(
        ["zstd", "-q", "-2", "-T2", "-o", str(dest / "delta.zst"), "-"],
        stdin=subprocess.PIPE,
    ) as proc:
        with proc.stdin as w:
            for j in range(0, n, B):
                u = x[j : j + B]
                h.update(u)
                z = (u - y[j : j + B]) + np.uint16(128)
                w.write(z.astype("u1").tobytes())
                w.write((z >> 8).astype("u1").tobytes())
        assert proc.wait() == 0
    dump(
        dest / "archive.json",
        dict(
            base=str(base),
            base_sha256=base_hash,
            step=step,
            words=n,
            sha256=h.hexdigest(),
            block_words=B,
            format="uint16-le-split-offset128-zstd-v1",
        ),
    )


def decode(src, target=None):
    m = json.loads((src / "archive.json").read_text())
    base = P(m["base"]) / W
    n = m["words"]
    b = m["block_words"]
    y = np.memmap(base, mode="r", dtype="<u2")
    assert len(y) == n
    h = hashlib.sha256()
    with subprocess.Popen(
        ["zstd", "-q", "-dc", str(src / "delta.zst")], stdout=subprocess.PIPE
    ) as proc:
        with proc.stdout as r:
            for j in range(0, n, b):
                k = min(b, n - j)
                l = np.frombuffer(r.read(k), dtype="u1")
                u = np.frombuffer(r.read(k), dtype="u1")
                assert len(l) == len(u) == k
                x = y[j : j + k] + l + (u.astype("<u2") << 8) - np.uint16(128)
                h.update(x)
                if target is not None:
                    target.write(x.tobytes())
            assert not r.read(1)
        assert proc.wait() == 0
    if h.hexdigest() != m["sha256"]:
        raise ValueError("BF16 weight SHA-256 mismatch")
    return m


def restore(src, dest):
    assert not dest.exists()
    if not (src / "archive.json").exists():
        assert (src / W).is_file()
        shutil.copytree(src, dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as t:
        stage = P(t) / "hf"
        shutil.copytree(
            src, stage, ignore=shutil.ignore_patterns("archive.json", "delta.zst")
        )
        with (stage / W).open("xb") as f:
            info = decode(src, f)
        assert sha(stage / W) == info["sha256"]
        stage.rename(dest)
        print("restored step", info["step"], "SHA-256", info["sha256"])


def link(p, d):
    t = p.with_name(p.name + ".link")
    t.unlink(missing_ok=True)
    t.symlink_to(d, target_is_directory=True)
    t.replace(p)


def commit(out, stage, score_wins, final):
    step = json.loads((stage / "archive.json").read_text())["step"]
    store = out / "checkpoints"
    store.mkdir(exist_ok=True)
    dst = store / f"step-{step}"
    if not dst.exists():
        size = sum(f.stat().st_size for f in stage.iterdir() if f.is_file())
        if shutil.disk_usage(out).free > size + int(1.12 * 2**30):
            tmp = store / (dst.name + ".writing")
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(stage, tmp)
            with (tmp / "delta.zst").open("rb") as f:
                os.fsync(f.fileno())
            decode(tmp)
            tmp.rename(dst)
        else:
            saved = (
                P(tempfile.mkdtemp(dir="/tmp", prefix="agent-ablation-backup-"))
                / dst.name
            )
            shutil.copytree(stage, saved)
            decode(saved)
            link(dst, saved)
            print("Disk low. Snapshot stored on tmpfs:", saved, flush=True)
    else:
        assert (
            decode(dst)["sha256"]
            == json.loads((stage / "archive.json").read_text())["sha256"]
        )
    link(out / "latest", dst)
    if score_wins:
        link(out / "best", dst)
    if final:
        link(out / "final", dst)
    keep = {
        p.resolve() for p in (out / "latest", out / "best", out / "final") if p.exists()
    }
    for old in store.glob("step-*"):
        if old.resolve() in keep or old.name.endswith(".writing"):
            continue
        if old.is_symlink():
            target = old.resolve()
            if (
                target.parent.parent == P("/tmp")
                and target.parent.name.startswith("agent-ablation-backup-")
                and target.name == old.name
            ):
                old.unlink()
                shutil.rmtree(target)
                target.parent.rmdir()
        elif (old / "archive.json").exists():
            shutil.rmtree(old)
    print(
        "snapshot",
        step,
        "bytes",
        (dst / "delta.zst").stat().st_size,
        "storage",
        str(dst.resolve()),
        flush=True,
    )


if __name__ == "__main__":
    restore(P(sys.argv[1]), P(sys.argv[2]))
