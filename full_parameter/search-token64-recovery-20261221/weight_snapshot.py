"""One rotating, lossless compressed delta from the protected BF16 start."""

import os, sys, hashlib, struct, json, zlib, shutil
from pathlib import Path
import numpy as np

chunk = 4 * 2**20


def delta(a, b):
    return np.bitwise_xor(
        np.frombuffer(a, dtype=np.uint8), np.frombuffer(b, dtype=np.uint8)
    ).tobytes()


def decode(base, snapshot, dest=None):
    h = hashlib.sha256()
    with base.open("rb") as src, snapshot.open("rb") as fp:
        step, n = struct.unpack("<QQ", fp.read(16))
        while n:
            length = struct.unpack("<I", fp.read(4))[0]
            buf = zlib.decompress(fp.read(length))
            assert len(buf) == min(n, chunk)
            val = delta(src.read(len(buf)).ljust(len(buf), b"\0"), buf)
            h.update(val)
            if dest is not None:
                dest.write(val)
            n -= len(val)
        if h.digest() != fp.read(32) or fp.read(1):
            raise ValueError("snapshot verification failed")
    return step, h.hexdigest()


def store(base, policy, out, step):
    from common import dump

    target = out / "latest.bf16.delta"
    part = out / "snapshot.writing"
    src = base / "model.safetensors"
    current = policy / "model.safetensors"
    h = hashlib.sha256()
    try:
        with src.open("rb") as f, current.open("rb") as g, part.open("wb") as w:
            w.write(struct.pack("<QQ", step, current.stat().st_size))
            while block := g.read(chunk):
                h.update(block)
                b = zlib.compress(
                    delta(f.read(len(block)).ljust(len(block), b"\0"), block), 1
                )
                if (
                    w.tell() + len(b) > 256 * 2**20
                    or shutil.disk_usage(out).free < 2 * 2**30
                ):
                    raise OSError("preserve space for final weights")
                w.write(struct.pack("<I", len(b)) + b)
            w.write(h.digest())
            w.flush()
            os.fsync(w.fileno())
        assert decode(src, part) == (step, h.hexdigest())
        part.replace(target)
        dump(
            out / "snapshot.json",
            dict(
                step=step,
                base=str(base),
                sha256=h.hexdigest(),
                bytes=target.stat().st_size,
            ),
        )
    except Exception as e:
        part.unlink(missing_ok=True)
        print("Snapshot skipped, keeping prior snapshot:", repr(e), flush=True)


if __name__ == "__main__":
    d = Path(__file__).resolve().parent / "token64"
    cfg = json.loads((d / "config.json").read_text())
    base = Path(cfg["resume_weights"])
    path = Path(sys.argv[1])
    path.mkdir(mode=0o700)
    for p in base.iterdir():
        if p.name not in ("evaluation.json", "policy_state.json", "model.safetensors"):
            shutil.copy2(p, path / p.name)
    with (path / "model.safetensors").open("xb") as dest:
        step, digest = decode(base / "model.safetensors", d / "latest.bf16.delta", dest)
    print("Restored BF16", step, digest)
