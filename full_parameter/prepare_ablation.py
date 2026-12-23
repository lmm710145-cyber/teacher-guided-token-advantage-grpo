"""Build a fresh, offline training workspace from an unpacked experiment archive."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

SOURCE = Path(__file__).resolve().parent
SOURCE_TREE = "agent-sft-full-20261208"
BACKUP = "autodl-export-20261207"
SPLIT = "resplit-80-10-10-sft30-rl70-seed42"
BENCHMARKS = {
    "alfworld": (
        "alfworld-token64-ablation-20261223",
        "runs/alfworld-Qwen3-1.7B/checkpoint-epoch-1",
        "runs/alfworld-Qwen3-4B/checkpoint-epoch-2",
    ),
    "webshop": (
        "search-token64-ablation-20261221",
        "search-more-20261219/student/retained/checkpoint-step-96",
        "search-teacher-plus2-20261219/start-step-96",
    ),
}
PAIRS = {
    "token100-grpo000": (1.0, 0.0),
    "token075-grpo025": (0.75, 0.25),
    "token025-grpo075": (0.25, 0.75),
    "token050-grpo050": (0.5, 0.5),
}


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, indent=2) + "\n")


def model_hashes(folder):
    index = folder / "model.safetensors.index.json"
    names = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if not names or any(
        Path(name).name != name or not name.endswith(".safetensors") for name in names
    ):
        raise ValueError(f"Invalid checkpoint index in {folder}")
    return {str(folder / name): digest(folder / name) for name in sorted(names)}


def prepare(env, archive, dest, bench_python):
    from grpo_traversal import ordered_tasks

    recipe, parent, teacher = BENCHMARKS[env]
    source_root = archive / SOURCE_TREE
    data = archive / BACKUP / SPLIT / env
    cfg = json.loads((SOURCE / f"{env}.json").read_text())
    if dest.exists() or dest.is_relative_to(SOURCE):
        raise ValueError("Choose a new directory outside the source tree")
    for split in ("train", "dev"):
        f = data / f"rl_{split}.jsonl"
        if digest(f) != cfg[split + "_sha256"]:
            raise ValueError(f"Wrong task split: {f}")
    with (data / "rl_train.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    order = [r["item_id"] for r in ordered_tasks(rows, cfg["seed"])]
    if len(set(order)) != len(order) or len(order) != cfg["train_tasks"]:
        raise ValueError("Task count or uniqueness mismatch")
    student, mentor = source_root / parent, source_root / teacher
    for ck in (student, mentor):
        online = json.loads((ck / "evaluation.json").read_text())["online"]
        if online["task_source_sha256"] != cfg["dev_sha256"]:
            raise ValueError(f"Wrong dev source in {ck}")
        if env == "webshop" and online["search_order"] != cfg["search_order"]:
            raise ValueError(f"Wrong ordering in {ck}")
    if not bench_python.is_file():
        raise FileNotFoundError(bench_python)
    hashes = model_hashes(student) | model_hashes(mentor)
    cfg.update(
        parent_checkpoint=str(student),
        teacher_checkpoint=str(mentor),
        model_hashes=hashes,
    )
    dest.mkdir(parents=True)
    root = dest / SOURCE_TREE
    (dest / BACKUP).symlink_to(archive / BACKUP, target_is_directory=True)
    for f in SOURCE.rglob("*"):
        if f.is_file() and (
            f.suffix in (".py", ".jinja", ".md", ".txt")
            or f in [SOURCE / "alfworld.json", SOURCE / "webshop.json"]
        ):
            out = root / f.relative_to(SOURCE)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)
    for sub in ("assets", "vendor"):
        (root / sub).symlink_to(source_root / sub, target_is_directory=True)
    (root / "bench-python.txt").write_text(str(bench_python) + "\n")
    queue = root / recipe
    write(queue / "task-order.json", order)
    control = queue / "control.json"
    write(
        control,
        dict(
            cfg,
            token_weight=0.5,
            grpo_weight=0.5,
            objective="Equal-weight reference",
            scratch=None,
            checkpointing=cfg["checkpointing"]
            if env == "alfworld"
            else "Reference configuration",
        ),
    )
    write(
        queue / "plan.json",
        dict(jobs=list(PAIRS)[:3], control=str(control), token_then_trajectory=PAIRS),
    )
    for job, (t, g) in PAIRS.items():
        scratch = (
            tempfile.mkdtemp(prefix=f"agent-ws-distill-{job}-", dir="/dev/shm")
            if env == "webshop"
            else tempfile.mkdtemp(prefix=f"agent-alf-{job}-", dir="/tmp")
        )
        write(
            queue / job / "config.json",
            dict(
                cfg,
                token_weight=t,
                grpo_weight=g,
                scratch=scratch,
                objective=f"Clipped GRPO, {t} token + {g} trajectory, separate KL",
            ),
        )
    return queue


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("env", choices=BENCHMARKS)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--bench-python", type=Path, required=True)
    a = cli.parse_args()
    print(
        prepare(a.env, a.archive.resolve(), a.dest.resolve(), a.bench_python.absolute())
    )
