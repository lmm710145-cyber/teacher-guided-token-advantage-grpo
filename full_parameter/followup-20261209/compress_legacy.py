import hashlib, json, os, subprocess, time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for src in sorted((root / "runs-legacy-bf16").rglob("*.safetensors")):
    dest = src.with_suffix(src.suffix + ".zst")
    if dest.exists():
        raise RuntimeError(f"Inspect existing archive {dest}")
    original = hashlib.file_digest(src.open("rb"), "sha256").hexdigest()
    tmp = dest.with_suffix(".zst.partial")
    subprocess.run(["zstd", "-3", "-T4", "-q", str(src), "-o", str(tmp)], check=True)
    proc = subprocess.Popen(
        ["zstd", "-q", "-d", "-c", str(tmp)], stdout=subprocess.PIPE
    )
    restored = hashlib.file_digest(proc.stdout, "sha256").hexdigest()
    assert proc.wait() == 0 and original == restored
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.rename(dest)
    meta = {
        "original": str(src),
        "archive": str(dest),
        "original_bytes": src.stat().st_size,
        "archive_bytes": dest.stat().st_size,
        "sha256": original,
        "roundtrip_verified": True,
        "restore_command": ["zstd", "-d", str(dest), "-o", str(src)],
    }
    dest.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    src.unlink()
    print(json.dumps(meta), flush=True)
