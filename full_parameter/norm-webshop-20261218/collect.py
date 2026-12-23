import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse, json, time
from common import DATA, read, tokenizer, dump
from grpo_collect import rollout_wave
from grpo_traversal import ordered_tasks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cursor", type=int, required=True)
    p.add_argument("--step", type=int, required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = ordered_tasks(read(DATA / c["env"] / "rl_train.jsonl"), c["seed"])
    selected = tasks[a.cursor : a.cursor + c["tasks_per_update"]]
    assert selected
    from vllm import LLM

    engine = LLM(
        model=a.policy,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.75,
        max_num_seqs=32,
        max_num_batched_tokens=4096,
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
    started = time.monotonic()
    jobs = [
        {"group": a.cursor + i, "task": t, "attempt": j}
        for i, t in enumerate(selected)
        for j in range(1, c["group_size"] + 1)
    ]
    es = rollout_wave(c, jobs, out / "wave", a.step, engine, tokenizer("1.7B"))
    assert len(es) == len(selected) * c["group_size"] and all(e["trace"] for e in es)
    dump(out / "episodes.json", es)
    dump(
        out / "summary.json",
        {
            "cursor_start": a.cursor,
            "cursor_end": a.cursor + len(selected),
            "tasks": len(selected),
            "trajectories": len(es),
            "seconds": time.monotonic() - started,
            "successes": sum(e["success"] for e in es),
            "mean_reward": sum(e["reward"] for e in es) / len(es),
            "item_ids": [t["item_id"] for t in selected],
        },
    )


if __name__ == "__main__":
    main()
