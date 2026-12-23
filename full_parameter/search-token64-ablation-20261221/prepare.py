from pathlib import Path as P
import json, hashlib, sys, tempfile, math, random

d = P(__file__).resolve().parent
root = d.parent


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.write_text(json.dumps(x, indent=2) + "\n")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


original = root / "search-distill-20261220/token64/config.json"
cfg = read(original)
assert (
    cfg["grpo_weight"] == cfg["token_weight"] == 0.5
    and cfg["teacher_top_k"] == 64
    and cfg["method"] == "token64"
)
assert "normalization" not in cfg and not cfg["group_filter"]
assert cfg["search_order"] == dict(
    mode="shuffled", seed=42, epoch=0, version="page-sha256-v1"
)
for key, count in [("parent_checkpoint", 328), ("teacher_checkpoint", 374)]:
    p = P(cfg[key])
    m = read(p / "evaluation.json")
    assert (
        m["step"] == 96
        and m["online"]["successes"] == count
        and m["online"]["search_order"] == cfg["search_order"]
    )
    assert m["online"]["task_source_sha256"] == cfg["dev_sha256"]
assert (
    cfg["train_tasks"] == 2311
    and cfg["dev_tasks"] == 413
    and cfg["expected_updates"] == 578
    and cfg["expected_trajectories"] == 18488
)
jobs = {}
for t, g in [(1.0, 0.0), (0.75, 0.25), (0.25, 0.75)]:
    name = "token%03d-grpo%03d" % (t * 100, g * 100)
    p = d / name
    p.mkdir()
    jobs[name] = [t, g]
    c = dict(
        cfg,
        token_weight=t,
        grpo_weight=g,
        scratch=tempfile.mkdtemp(
            prefix="agent-ws-distill-" + name + "-", dir="/dev/shm"
        ),
        objective=f"Clipped GRPO with {t} local token advantage and {g} trajectory advantage plus 0.01 SFT reference KL. Unnormalized top64 mask.",
        checkpointing="Optimizer/RNG atomic tmpfs every 8 updates and dev. Verified SFT-based lossless delta for best, final and latest dev.",
    )
    write(p / "config.json", c)
write(
    d / "plan.json",
    dict(
        jobs=list(jobs),
        token_then_trajectory=jobs,
        control=str(original),
        previous_queue="search-token64-recovery-20261221",
        expected_trajectories=3 * 18488,
        expected_updates=3 * 578,
        dev_evals_per_job=19,
    ),
)
for path, h in cfg["model_hashes"].items():
    assert digest(P(path)) == h
data = root.parent / "autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42/webshop"
for k in ["train", "dev"]:
    assert digest(data / f"rl_{k}.jsonl") == cfg[k + "_sha256"]
tasks = [
    json.loads(x)["item_id"] for x in (data / "rl_train.jsonl").read_text().splitlines()
]
random.Random(42).shuffle(tasks)
assert len(tasks) == len(set(tasks)) == 2311
assert tasks[:1992] == [
    k
    for f in sorted((original.parent / "updates").glob("*.json"))
    for k in read(f)["rollout"]["item_ids"]
]
for n in ["rl_dev", "rl_test", "sft_train_tasks"]:
    assert not set(tasks) & {
        json.loads(x)["item_id"]
        for x in (data / (n + ".jsonl")).read_text().splitlines()
    }
write(d / "task-order.json", tasks)
print("OK", jobs, len(tasks))
