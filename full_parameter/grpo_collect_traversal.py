"""Collect a full valid batch or stop exactly at a dev coverage boundary.

Unfinished valid groups are carried across evaluation under the unchanged policy.
Only the final batch may sample beyond the first traversal to complete four groups.
"""

import argparse
import json
import os
import time
from pathlib import Path
from grpo_collect import rollout_wave
from grpo_group_filter import ValidGroupBatch
from grpo_traversal import task_at
from common import DATA, read, tokenizer, dump, sha


def main():
    p = argparse.ArgumentParser()
    for arg in ["config", "checkpoint", "out", "pending"]:
        p.add_argument("--" + arg, required=True)
    for arg in ["step", "cursor", "stop-cursor"]:
        p.add_argument("--" + arg, type=int, required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = read(DATA / c["env"] / "rl_train.jsonl")
    tok = tokenizer(c["size"])
    started = time.monotonic()
    pending = json.loads(Path(a.pending).read_text())
    collector = ValidGroupBatch(c["groups_per_update"], c["group_size"])
    for group in sorted({e["group"] for e in pending}):
        assert collector.offer([e for e in pending if e["group"] == group])["accepted"]
    assert collector.missing > 0
    from vllm import LLM

    gpu_fraction = float(os.environ.get("GRPO_VLLM_GPU_FRACTION", ".75"))
    token_budget = int(os.environ.get("GRPO_VLLM_BATCHED_TOKENS", "4096"))
    dump(
        out / "inference_runtime.json",
        {
            "gpu_memory_utilization": gpu_fraction,
            "max_num_batched_tokens": token_budget,
        },
    )
    engine = LLM(
        model=a.checkpoint,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=gpu_fraction,
        max_num_seqs=32,
        max_num_batched_tokens=token_budget,
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=c["seed"],
        logprobs_mode="raw_logprobs",
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32],
        },
    )
    cursor = a.cursor
    decisions = []
    wave = 0
    all_turns = 0
    all_tokens = 0
    while collector.missing and cursor < a.stop_cursor:
        if (
            len(decisions) >= c["max_candidate_groups_per_update"]
            or time.monotonic() - started > c["max_collection_seconds"]
        ):
            raise RuntimeError(
                "Valid-batch collection limit exceeded; no partial update permitted"
            )
        jobs = []
        positions = []
        chosen = set()
        while (
            len(positions)
            < min(
                collector.missing, c["max_candidate_groups_per_update"] - len(decisions)
            )
            and cursor < a.stop_cursor
        ):
            position = cursor
            task = task_at(tasks, c["seed"], position)
            cursor += 1
            if task["item_id"] in collector.seen or task["item_id"] in chosen:
                assert position >= len(tasks), "First traversal must never skip a task"
                continue
            chosen.add(task["item_id"])
            positions.append(position)
            jobs.extend(
                {"group": position, "task": task, "attempt": attempt}
                for attempt in range(1, c["group_size"] + 1)
            )
        if not jobs:
            continue
        wave += 1
        dump(
            out / "progress.json",
            {
                "step": a.step,
                "cursor": cursor,
                "stop_cursor": a.stop_cursor,
                "valid_groups": len(collector.accepted),
                "new_candidate_groups": len(decisions),
                "sampling_groups": len(positions),
            },
        )
        episodes = rollout_wave(c, jobs, out / f"wave-{wave}", a.step, engine, tok)
        for position in positions:
            members = sorted(
                [e for e in episodes if e["group"] == position],
                key=lambda e: e["attempt"],
            )
            decisions.append(
                collector.offer(members)
                | {"position": position, "tail_refill": position >= len(tasks)}
            )
        all_turns += sum(len(e["trace"]) for e in episodes)
        all_tokens += sum(len(t["output_ids"]) for e in episodes for t in e["trace"])
    accepted = [e for group in collector.accepted for e in group]
    if not collector.missing:
        assert accepted == collector.batch()
    assert not collector.missing or cursor == a.stop_cursor
    dump(out / "episodes.json", accepted)
    dump(
        out / "summary.json",
        {
            "step": a.step,
            "cursor_start": a.cursor,
            "cursor_end": cursor,
            "stop_cursor": a.stop_cursor,
            "seconds": time.monotonic() - started,
            "batch_complete": collector.missing == 0,
            "carried_groups": len(pending) // c["group_size"],
            "accepted_groups": len(collector.accepted),
            "trajectories": len(accepted),
            "candidate_groups": len(decisions),
            "discarded_groups": sum(not g["accepted"] for g in decisions),
            "groups": decisions,
            "all_sampled_turns": all_turns,
            "all_sampled_tokens": all_tokens,
            "policy_checkpoint": a.checkpoint,
            "train_sha256": sha(DATA / c["env"] / "rl_train.jsonl"),
        },
    )


if __name__ == "__main__":
    main()
