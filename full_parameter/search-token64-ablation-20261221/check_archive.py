from archive import P, W, encode, restore, sha
import tempfile, json

p = P("../search-distill-20261220/token64").resolve()
base = P(json.loads((p / "config.json").read_text())["parent_checkpoint"])
with tempfile.TemporaryDirectory(dir="/tmp", prefix="agent-archive-test-") as t:
    d = P(t)
    source = p / "best"
    encode(base, source, d / "stage", 384, sha(base / W))
    restore(d / "stage", d / "restored")
    assert sha(source / W) == sha(d / "restored" / W)
    print(
        "verified:", (source / W).stat().st_size, (d / "stage/delta.zst").stat().st_size
    )
