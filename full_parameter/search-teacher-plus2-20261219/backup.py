from pathlib import Path as P
import hashlib, shutil, json, time, os

here = P(__file__).resolve().parent
prior = here.parent / "search-more-20261219/teacher"
source = prior / "retained/checkpoint-epoch-3"
dest = here / "start-step-96"
assert not dest.exists() and (prior / "best").resolve() == source
assert shutil.disk_usage(here).free > 48 * 2**30
ev = json.loads((source / "evaluation.json").read_text())
assert (
    ev["step"] == 96 and ev["online"]["successes"] == 374 and ev["online"]["complete"]
)
parts = set(
    json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ].values()
)
assert len(parts) == 3 and parts == {p.name for p in source.glob("*.safetensors")}
tmp = here / "start-step-96.writing"
tmp.mkdir(mode=0o700)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


hashes = {}
for p in sorted(source.iterdir()):
    assert p.is_file() and not p.is_symlink()
    q = tmp / p.name
    shutil.copyfile(p, q)
    with q.open("rb") as f:
        os.fsync(f.fileno())
    assert not p.samefile(q)
    hashes[p.name] = sha(p)
    assert hashes[p.name] == sha(q)
    q.chmod(0o400)
tmp.chmod(0o500)
tmp.rename(dest)
record = dict(
    source=str(source),
    backup=str(dest),
    verified_sha256=hashes,
    bytes=sum(p.stat().st_size for p in dest.iterdir()),
    time=time.time(),
)
(here / "backup.json").write_text(json.dumps(record, indent=2) + "\n")
print("verified", record["bytes"], len(hashes))
