"""Partition an existing train split into disjoint SFT (30%) and RL (70%) tasks."""

import argparse
import collections
import hashlib
import json
import random
import shutil
from pathlib import Path


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {
        "source": str(args.source.resolve()),
        "seed": args.seed,
        "sft_fraction_of_train": 0.3,
        "rl_fraction_of_train": 0.7,
        "selection": "category-stratified; select only tasks with existing SFT demonstrations",
        "datasets": {},
    }
    source_hashes = []
    for env in ("alfworld", "webshop"):
        source = args.source / env
        destination = args.output / env
        destination.mkdir()
        tasks = read(source / "rl_train.jsonl")
        demo_rows = read(source / "sft_train.jsonl")
        demos = {r["item_id"]: r for r in demo_rows}
        assert len(demos) == len(demo_rows)
        assert len({r["item_id"] for r in tasks}) == len(tasks)
        assert set(demos) <= {r["item_id"] for r in tasks}
        field = "task_type" if env == "alfworld" else "category"
        counts = collections.Counter(r[field] for r in tasks)
        target = (3 * len(tasks) + 5) // 10
        quotas = {category: 3 * n // 10 for category, n in counts.items()}
        remainder = target - sum(quotas.values())
        order = sorted(
            counts, key=lambda category: (-(3 * counts[category] % 10), category)
        )
        for category in order[:remainder]:
            quotas[category] += 1
        selected = set()
        rng = random.Random(args.seed)
        for category in sorted(counts):
            candidates = sorted(
                r["item_id"]
                for r in tasks
                if r[field] == category and r["item_id"] in demos
            )
            assert len(candidates) >= quotas[category], (
                f"Insufficient SFT demonstrations: {env}/{category}"
            )
            rng.shuffle(candidates)
            selected.update(candidates[: quotas[category]])
        sft_tasks = [r for r in tasks if r["item_id"] in selected]
        rl_tasks = [r for r in tasks if r["item_id"] not in selected]
        assert len(sft_tasks) == target
        write(destination / "sft_train.jsonl", [demos[r["item_id"]] for r in sft_tasks])
        write(destination / "sft_train_tasks.jsonl", sft_tasks)
        write(destination / "rl_train.jsonl", rl_tasks)
        shutil.copyfile(
            source / "rl_train.jsonl", destination / "train_tasks_all.jsonl"
        )
        for split in ("dev", "test"):
            for kind in ("rl", "sft"):
                shutil.copyfile(
                    source / f"{kind}_{split}.jsonl",
                    destination / f"{kind}_{split}.jsonl",
                )
        write(
            destination / "train_assignment.jsonl",
            [
                {
                    "item_id": r["item_id"],
                    "category": r[field],
                    "training_use": "sft" if r["item_id"] in selected else "rl_only",
                    "existing_sft_available": r["item_id"] in demos,
                }
                for r in tasks
            ],
        )
        summary["datasets"][env] = {
            "train_total": len(tasks),
            "sft_train": len(sft_tasks),
            "rl_train": len(rl_tasks),
            "sft_percentage": 100 * len(sft_tasks) / len(tasks),
            "rl_percentage": 100 * len(rl_tasks) / len(tasks),
            "categories": {
                category: {
                    "train_total": counts[category],
                    "sft": quotas[category],
                    "rl_only": counts[category] - quotas[category],
                }
                for category in sorted(counts)
            },
            "dev_test_unchanged": True,
        }
        for path in sorted(source.glob("*.jsonl")):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            source_hashes.append({"path": str(path.resolve()), "sha256": digest})
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    (args.output / "source_sha256.json").write_text(
        json.dumps(source_hashes, indent=2) + "\n"
    )
    (args.output / "README.txt").write_text(
        "在去重后的 80/10/10 划分上，将 train 分为互斥的 SFT 30% 与 RL 70%，种子 42。\n"
        "按完整 train 的类别分布分配 SFT 名额，再从各类别已有示范的任务中随机选择。\n"
        "任务数量按最接近的整数取整，类别名额采用最大余数法。\n"
        "sft_train.jsonl：仅包含选中的 30% 任务示范，用于 SFT 训练。\n"
        "sft_train_tasks.jsonl：上述 SFT 任务的环境任务清单。\n"
        "rl_train.jsonl：剩余 70% 任务，仅供 RL 训练，与 SFT 任务不重叠。\n"
        "train_tasks_all.jsonl：划分前全部训练任务，仅作索引与核对，不是新的 RL 训练输入。\n"
        "rl_dev/test 和 sft_dev/test 原样复制；sft_test 仅供评测。\n"
        "train_assignment.jsonl：每个训练任务的用途及原先是否存在示范。\n"
        "原有 SFT 示范中，属于 RL-only 的部分没有放入本目录的 sft_train。\n"
        "原始备份和上一版划分保留；任务内 native_split 和环境路径保持原值。\n"
        "本版继承上一版混合重划分：新 test 可能包含旧实验训练过的任务。\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
