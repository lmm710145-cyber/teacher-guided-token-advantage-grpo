"""Deduplicate tasks, then create reproducible category-stratified 80/10/10 splits."""

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

SPLITS = ("train", "dev", "test")
WEIGHTS = (8, 1, 1)


def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def task_key(env, row):
    if env == "alfworld":
        return row["task_spec"]
    return json.dumps(
        [row["asin"], sorted(set(row["attributes"])), row["goal_options"]],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def targets(total):
    counts = [total * w // 10 for w in WEIGHTS]
    order = sorted(range(3), key=lambda i: (-(total * WEIGHTS[i] % 10), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return dict(zip(SPLITS, counts))


def allocate(categories):
    """Round category quotas while satisfying exact whole-dataset split sizes."""
    sizes = {name: len(rows) for name, rows in categories.items()}
    totals = targets(sum(sizes.values()))
    quotas = {
        c: {s: n * w // 10 for s, w in zip(SPLITS, WEIGHTS)} for c, n in sizes.items()
    }
    remaining = {s: totals[s] - sum(q[s] for q in quotas.values()) for s in SPLITS}
    while sum(remaining.values()):
        options = [
            (sizes[c] * w - 10 * quotas[c][s], c, s)
            for c in sorted(sizes)
            if sum(quotas[c].values()) < sizes[c]
            for s, w in zip(SPLITS, WEIGHTS)
            if remaining[s] > 0
        ]
        _, category, split = max(options)
        quotas[category][split] += 1
        remaining[split] -= 1
    return quotas, totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "seed": args.seed,
        "ratios": dict(zip(SPLITS, [0.8, 0.1, 0.1])),
        "source": str(args.source.resolve()),
        "datasets": {},
    }
    hashes = []
    for env in ("alfworld", "webshop"):
        source = args.source / env
        destination = args.output / env
        destination.mkdir()
        demos = {}
        demo_origin = {}
        for split in ("train", "dev"):
            for row in read(source / f"sft_{split}.jsonl"):
                assert row["item_id"] not in demos
                demos[row["item_id"]] = row
                demo_origin[row["item_id"]] = split
        groups = collections.defaultdict(list)
        original = []
        for split in SPLITS:
            for row in read(source / f"rl_{split}.jsonl"):
                original.append((split, row))
                groups[task_key(env, row)].append(row)
        all_ids = [r["item_id"] for _, r in original]
        assert len(all_ids) == len(set(all_ids))
        assert set(demos) <= set(all_ids)
        category_field = "task_type" if env == "alfworld" else "category"
        chosen = {}
        categories = collections.defaultdict(list)
        for key, members in sorted(groups.items()):
            assert len({r[category_field] for r in members}) == 1
            # Keep an existing usable demonstration when available; no synthetic targets.
            representative = min(
                members, key=lambda r: (r["item_id"] not in demos, r["item_id"])
            )
            chosen[key] = representative
            categories[representative[category_field]].append(representative)
        quotas, totals = allocate(categories)
        partitions = {split: [] for split in SPLITS}
        rng = random.Random(args.seed)
        for category, members in sorted(categories.items()):
            members.sort(key=lambda r: r["item_id"])
            rng.shuffle(members)
            offset = 0
            for split in SPLITS:
                size = quotas[category][split]
                partitions[split].extend(members[offset : offset + size])
                offset += size
            assert offset == len(members)
        assignment = {}
        for split, rows in partitions.items():
            rng.shuffle(rows)
            for row in rows:
                assignment[task_key(env, row)] = split
        migration = {old: {new: 0 for new in SPLITS} for old in SPLITS}
        provenance = []
        for old_split, row in original:
            key = task_key(env, row)
            selected = chosen[key]["item_id"]
            retained = row["item_id"] == selected
            new_split = assignment[key]
            if retained:
                migration[old_split][new_split] += 1
            provenance.append(
                {
                    "item_id": row["item_id"],
                    "old_rl_split": old_split,
                    "old_sft_split": demo_origin.get(row["item_id"]),
                    "dedup_key": key,
                    "retained": retained,
                    "representative_id": selected,
                    "new_split": new_split,
                }
            )
        write_rows(destination / "provenance.jsonl", provenance)
        sft_counts = {}
        for split, rows in partitions.items():
            assert len(rows) == totals[split]
            write_rows(destination / f"rl_{split}.jsonl", rows)
            sft_rows = [demos[r["item_id"]] for r in rows if r["item_id"] in demos]
            write_rows(destination / f"sft_{split}.jsonl", sft_rows)
            sft_counts[split] = len(sft_rows)
        report["datasets"][env] = {
            "dedup_rule": "task_spec including room"
            if env == "alfworld"
            else "asin + sorted unique attributes + goal_options; price ignored",
            "representative_rule": "prefer existing SFT, then lexicographically smallest item_id",
            "original_tasks": len(original),
            "unique_tasks": len(chosen),
            "duplicates_removed": len(original) - len(chosen),
            "rl_counts": totals,
            "sft_counts": sft_counts,
            "category_counts": quotas,
            "retained_tasks_old_to_new": migration,
            "tasks_without_sft": len(chosen) - sum(sft_counts.values()),
        }
        for file in sorted(source.glob("*.jsonl")):
            with file.open("rb") as stream:
                hashes.append(
                    {
                        "path": str(file.resolve()),
                        "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                    }
                )
    dump(args.output / "summary.json", report)
    dump(args.output / "source_sha256.json", hashes)
    (args.output / "README.txt").write_text(
        "ALFWorld / WebShop 去重后重新划分，随机种子 42，任务比例 80%/10%/10%。\n"
        "以原 current 下 rl_train/dev/test 的并集作为任务池，按类别分层。\n"
        "ALFWorld 按 task_spec（含房间）去重，每组只保留一个 trial。\n"
        "WebShop 按商品 ASIN、属性集合、规格选项去重，不以价格区分任务组。\n"
        "重复组优先保留已有 SFT 示范的任务，再按 item_id 字典序选择。\n"
        "rl_*.jsonl 是任务清单；sft_*.jsonl 仅包含对应保留任务的已有示范。\n"
        "SFT 不另行按比例划分，没有示范的任务不补造示范，因此 SFT 比例不保证 80/10/10。\n"
        "sft_test 仅用于留出评测；训练只能使用新 train，选模型使用新 dev。\n"
        "旧 test 已参与混合，新 test 也可能包含旧训练任务。旧模型的评测不能作为新划分下的未见任务评测。\n"
        "native_split、game_file 等原始环境字段保留原值；新划分以文件名为准。\n"
        "provenance.jsonl 记录全部原始任务的去留、代表任务和新划分，支持追溯。\n"
        "原始数据未修改；summary.json 包含计数和类别分布。\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
