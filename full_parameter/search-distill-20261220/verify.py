from pathlib import Path as P
import hashlib, json, sys

d = P(__file__).resolve().parent
root = d.parent


def read(p):
    return json.loads(p.read_text())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


student = root / "search-more-20261219/student/retained/checkpoint-step-96"
teacher = root / "search-teacher-plus2-20261219/start-step-96"
bak = read(teacher.parent / "backup.json")
cfg = read(root / "search-grpo-20261219/webshop-1.7B/config.json")
assert bak["backup"] == str(teacher) and cfg["parent_checkpoint"] == str(student)
hashes = {}
for p, n in [(student, 328), (teacher, 374)]:
    m = read(p / "evaluation.json")
    assert (
        m["step"] == 96
        and m["online"]["successes"] == n
        and m["online"]["search_order"] == cfg["search_order"]
    )
    assert m["online"]["task_source_sha256"] == cfg["dev_sha256"]
    for f in p.glob("*.safetensors"):
        hashes[str(f)] = digest(f)
        assert hashes[str(f)] == (
            cfg["sft_weights_sha256"]
            if p == student
            else bak["verified_sha256"][f.name]
        )
assert len(hashes) == 4 and digest(student / "tokenizer.json") == digest(
    teacher / "tokenizer.json"
)
data = root.parent / "autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42/webshop"
for split in ["train", "dev"]:
    assert digest(data / f"rl_{split}.jsonl") == cfg[split + "_sha256"]
(d / "verified.json").write_text(
    json.dumps(
        dict(
            student=str(student),
            teacher=str(teacher),
            model_hashes=hashes,
            search_order=cfg["search_order"],
        ),
        indent=2,
    )
)
print("input hashes verified")
