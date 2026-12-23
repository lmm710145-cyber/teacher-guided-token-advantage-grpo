from pathlib import Path
import json, statistics, hashlib

r = Path(__file__).resolve().parents[1]
root = r.parent
report = {}
base_paths = {
    "4B": root / "runs/webshop-Qwen3-4B/dev-epoch-3.0/task_results.json",
    "1.7B": root
    / "followup-20261209/webshop-1.7B-fresh-one-epoch/dev-step-16/task_results.json",
}
for size, bp in base_paths.items():
    p = r / f"webshop-{size}"
    train = [json.loads(l) for l in (p / "train.jsonl").open()]
    roll = [json.loads(l) for l in (p / "rollouts.jsonl").open()]
    groups = [g for b in roll for g in b["groups"]]
    valid = [g for g in groups if g["accepted"]]
    base = {x["item_id"]: x for x in json.loads(bp.read_text())}
    result = {
        "updates": len(train),
        "effective_tasks": len({g["item_id"] for g in valid}),
        "rl_pool_tasks": 2311,
        "effective_trajectories": len(valid) * 8,
        "sampled_groups": len(groups),
        "discarded_groups": len(groups) - len(valid),
        "valid_all_failed_groups": sum(g["successes"] == 0 for g in valid),
        "valid_7_success_groups": sum(g["successes"] == 7 for g in valid),
        "average_lr": statistics.mean(x["learning_rate"] for x in train),
        "mean_kl_to_reference": statistics.mean(x["kl"] for x in train),
        "mean_backend_logprob_error": statistics.mean(
            x["behavior_mean_abs_error"] for x in train
        ),
        "paired_evaluations": {},
    }
    for step in [8, 16, 24, 32]:
        rows = json.loads((p / f"dev-step-{step}/task_results.json").read_text())
        d = {x["item_id"]: x for x in rows}
        assert d.keys() == base.keys()
        result["paired_evaluations"][step] = {
            "fixed": [k for k in d if d[k]["success"] and not base[k]["success"]],
            "lost": [k for k in d if not d[k]["success"] and base[k]["success"]],
            "reward_up": [k for k in d if d[k]["reward"] > base[k]["reward"] + 1e-8],
            "reward_down": [k for k in d if d[k]["reward"] < base[k]["reward"] - 1e-8],
            "success_rate": sum(x["success"] for x in rows) / len(rows),
            "mean_reward": sum(x["reward"] for x in rows) / len(rows),
            "invalid_format_turns": sum(x["invalid_format"] for x in rows),
            "context_limit_attempts": sum(
                x["stop_reason"] == "context_limit" for x in rows
            ),
            "length_limit_turns": sum(x["generation_limit_turns"] for x in rows),
        }
    report[size] = result
manifest = json.loads((r / "code-manifest.json").read_text())
report["code_snapshot_matches"] = {
    name: hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    for name, digest in manifest.items()
}
report["weight_diff_1.7B"] = json.loads(
    (Path(__file__).parent / "weight-diff-1.7B.json").read_text()
)
report["weight_diff_1.7B"].pop("tensor_counts")
report["limitations"] = [
    "Single seed and 32 updates; no causal hyperparameter ablation performed.",
    "Non-best 4B GRPO weights not retained; cannot reconstruct its final parameter differences.",
    "Per-turn training traces were temporary and removed after completion; cannot retrospectively localize action-level failure reasons.",
]
(Path(__file__).parent / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(
    "Report saved; snapshot mismatches:",
    [k for k, v in report["code_snapshot_matches"].items() if not v],
)
