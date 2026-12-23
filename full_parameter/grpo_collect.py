"""Collect four valid groups using a frozen vLLM policy, resampling constant groups."""

import os

os.environ["GRPO_ISOLATE_SESSIONS"] = "1"
os.environ["SFT_CPU_THREADS"] = "1"
os.environ.pop("PYTORCH_ALLOC_CONF", None)
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
import argparse, hashlib, json, time, random
from pathlib import Path
from common import ROOT, DATA, read, tokenizer, render, dump, event
from evaluate import parse_turn
from evaluate_fast import EnvPool
from grpo_group_filter import ValidGroupBatch


def rollout_wave(c, jobs, out, step, engine, tok):
    from vllm import SamplingParams

    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    pool = EnvPool(out, 8 if c["env"] == "alfworld" else 4)
    prefix = read(DATA / c["env"] / "sft_train.jsonl")[0]["messages"][:2]
    episodes = []
    active = {}
    cycle = 0

    def finish(slot, reason):
        s = active.pop(slot)
        episodes.append(
            {k: v for k, v in s.items() if k not in ["messages", "slot", "task"]}
            | {"reason": reason, "success": s["reward"] >= 1 - 1e-8}
        )

    try:
        initial = pool.call_many(
            [
                {"op": "reset", "env": c["env"], "slot": i, "task": job["task"]}
                for i, job in enumerate(jobs)
            ]
        )
        for slot, (job, reply) in enumerate(zip(jobs, initial)):
            active[slot] = {
                "slot": slot,
                "task": job["task"],
                "item_id": job["task"]["item_id"],
                "group": job["group"],
                "attempt": job["attempt"],
                "reward": 0.0,
                "trace": [],
                "invalid_format": 0,
                "length_hits": 0,
                "initial_observation_sha256": hashlib.sha256(
                    reply["observation"].encode()
                ).hexdigest(),
                "messages": [dict(x) for x in prefix]
                + [{"role": "user", "content": reply["observation"]}],
            }
        while active:
            states = []
            prompts = []
            params = []
            for slot, s in list(active.items()):
                ids = tok.encode(render(s["messages"], True), add_special_tokens=False)
                if len(ids) + 256 > 8192:
                    finish(slot, "context_limit")
                    continue
                key = f"42|{c['env']}|{s['item_id']}|{s['attempt']}|{len(s['trace'])}|{step}"
                seed = (
                    int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
                    & 0x7FFFFFFF
                )
                states.append(s)
                prompts.append({"prompt_token_ids": ids})
                params.append(
                    SamplingParams(
                        temperature=1.0,
                        top_p=1.0,
                        top_k=-1,
                        max_tokens=256,
                        logprobs=0,
                        stop=["\nFeedback:", "\nObservation:", "\nUser:", "\nHuman:"],
                        stop_token_ids=[tok.eos_token_id, 151643],
                        skip_special_tokens=False,
                        seed=seed,
                    )
                )
            if states:
                outputs = engine.generate(prompts, params, use_tqdm=False)
                requests = []
                texts = []
                for s, prompt, response in zip(states, prompts, outputs):
                    assert response.prompt_token_ids == prompt["prompt_token_ids"]
                    answer = response.outputs[0]
                    ids = list(answer.token_ids)
                    assert ids and len(ids) == len(answer.logprobs)
                    logps = [
                        float(lp[token].logprob)
                        for token, lp in zip(ids, answer.logprobs)
                    ]
                    action, text, _ = parse_turn(
                        tok.decode(ids, skip_special_tokens=True)
                    )
                    s["trace"].append(
                        {
                            "prompt_ids": prompt["prompt_token_ids"],
                            "output_ids": ids,
                            "behavior_logprobs": logps,
                        }
                    )
                    s["invalid_format"] += not bool(action)
                    s["length_hits"] += answer.finish_reason == "length"
                    texts.append(text)
                    requests.append(
                        {
                            "op": "step",
                            "env": c["env"],
                            "slot": s["slot"],
                            "action": action or "invalid_action",
                        }
                    )
                for s, text, reply in zip(states, texts, pool.call_many(requests)):
                    # Keep raw native reward, including fractional WebShop purchase scores.
                    s["reward"] = float(reply["reward"])
                    s["messages"] += [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": reply["observation"]},
                    ]
                    if reply["done"] or s["reward"] >= 1 - 1e-8:
                        finish(s["slot"], "environment_done")
                    elif len(s["trace"]) >= c["max_turns"]:
                        finish(s["slot"], "turn_limit")
            cycle += 1
            dump(
                out / "progress.json",
                {
                    "step": step,
                    "cycle": cycle,
                    "completed": len(episodes),
                    "active": len(active),
                    "seconds": time.monotonic() - start,
                },
            )
    finally:
        pool.close()
    assert len(episodes) == len(jobs)
    for g in set(e["group"] for e in episodes):
        assert (
            len({e["initial_observation_sha256"] for e in episodes if e["group"] == g})
            == 1
        )
    return episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--cursor", type=int, required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(c["size"])
    start = time.monotonic()
    from vllm import LLM

    engine = LLM(
        model=a.checkpoint,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=42,
        logprobs_mode="raw_logprobs",
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32],
        },
    )
    tasks = read(DATA / c["env"] / "rl_train.jsonl")
    cursor = a.cursor
    orders = {}
    collector = ValidGroupBatch(c["groups_per_update"], c["group_size"])
    wave = 0
    total_turns = 0
    total_tokens = 0
    sampled_reward = 0.0
    sampled_success = 0
    while collector.missing:
        candidates = len(collector.decisions)
        if (
            candidates >= min(c["max_candidate_groups_per_update"], len(tasks))
            or time.monotonic() - start > c["max_collection_seconds"]
        ):
            dump(
                out / "collection_limit.json",
                {
                    "step": a.step,
                    "accepted_groups": len(collector.accepted),
                    "candidate_groups": candidates,
                    "cursor": cursor,
                    "no_update_performed": True,
                },
            )
            raise RuntimeError(
                "Collection limit reached before four valid groups; refusing partial update"
            )
        count = min(
            collector.missing,
            c["max_candidate_groups_per_update"] - candidates,
            len(tasks) - len(collector.seen),
        )
        jobs = []
        for group in range(candidates, candidates + count):
            while True:
                epoch, index = divmod(cursor, len(tasks))
                cursor += 1
                if epoch not in orders:
                    order = list(range(len(tasks)))
                    random.Random(c["seed"] + epoch).shuffle(order)
                    orders[epoch] = order
                task = tasks[orders[epoch][index]]
                if task["item_id"] not in collector.seen and task["item_id"] not in {
                    j["task"]["item_id"] for j in jobs
                }:
                    break
            for attempt in range(1, c["group_size"] + 1):
                jobs.append({"group": group, "task": task, "attempt": attempt})
        wave += 1
        dump(
            out / "collection_progress.json",
            {
                "step": a.step,
                "wave": wave,
                "accepted_groups": len(collector.accepted),
                "required_groups": collector.target,
                "candidate_groups": candidates,
                "discarded_groups": candidates - len(collector.accepted),
                "cursor": cursor,
                "sampling_groups": count,
                "seconds": time.monotonic() - start,
            },
        )
        episodes = rollout_wave(c, jobs, out / f"wave-{wave}", a.step, engine, tok)
        for group in range(candidates, candidates + count):
            members = sorted(
                [e for e in episodes if e["group"] == group], key=lambda e: e["attempt"]
            )
            decision = collector.offer(members)
            event(out / "groups.jsonl", {"step": a.step, "wave": wave, **decision})
        total_turns += sum(len(e["trace"]) for e in episodes)
        total_tokens += sum(len(t["output_ids"]) for e in episodes for t in e["trace"])
        sampled_reward += sum(e["reward"] for e in episodes)
        sampled_success += sum(e["success"] for e in episodes)
        dump(
            out / "collection_progress.json",
            {
                "step": a.step,
                "wave": wave,
                "accepted_groups": len(collector.accepted),
                "required_groups": collector.target,
                "candidate_groups": len(collector.decisions),
                "discarded_groups": len(collector.decisions) - len(collector.accepted),
                "cursor": cursor,
                "seconds": time.monotonic() - start,
            },
        )
    accepted = collector.batch()
    n = len(collector.decisions) * c["group_size"]
    dump(out / "episodes.json", accepted)
    dump(
        out / "summary.json",
        {
            "step": a.step,
            "cursor_start": a.cursor,
            "cursor_end": cursor,
            "seconds": time.monotonic() - start,
            "trajectories": len(accepted),
            "candidate_groups": len(collector.decisions),
            "accepted_groups": len(collector.accepted),
            "discarded_groups": len(collector.decisions) - len(collector.accepted),
            "sampled_trajectories": n,
            "waves": wave,
            "mean_reward": sum(e["reward"] for e in accepted) / len(accepted),
            "success_rate": sum(e["success"] for e in accepted) / len(accepted),
            "sampled_mean_reward": sampled_reward / n,
            "sampled_success_rate": sampled_success / n,
            "turns": sum(len(e["trace"]) for e in accepted),
            "generated_tokens": sum(
                len(t["output_ids"]) for e in accepted for t in e["trace"]
            ),
            "all_sampled_turns": total_turns,
            "all_sampled_tokens": total_tokens,
            "groups": collector.decisions,
            "complete": True,
            "policy_checkpoint": a.checkpoint,
            "train_sha256": __import__("common").sha(
                DATA / c["env"] / "rl_train.jsonl"
            ),
        },
    )


if __name__ == "__main__":
    main()
