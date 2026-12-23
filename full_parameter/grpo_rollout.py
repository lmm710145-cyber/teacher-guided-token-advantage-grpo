"""One frozen-policy group rollout. Exact input/output IDs and raw log-probabilities."""

import os

os.environ["GRPO_ISOLATE_SESSIONS"] = "1"
os.environ["SFT_CPU_THREADS"] = "1"
os.environ.pop("PYTORCH_ALLOC_CONF", None)
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
import argparse, hashlib, json, time
from pathlib import Path
from common import ROOT, DATA, read, tokenizer, render, dump, event
from evaluate import parse_turn
from evaluate_fast import EnvPool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--step", type=int, required=True)
    a = p.parse_args()
    c = json.loads(Path(a.config).read_text())
    jobs = json.loads(Path(a.jobs).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(c["size"])
    start = time.monotonic()
    from vllm import LLM, SamplingParams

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
                key = f"42|{c['env']}|{s['item_id']}|{s['attempt']}|{len(s['trace'])}|{a.step}"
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
                    "step": a.step,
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
    dump(out / "episodes.json", episodes)
    dump(
        out / "summary.json",
        {
            "seconds": time.monotonic() - start,
            "trajectories": len(episodes),
            "mean_reward": sum(e["reward"] for e in episodes) / len(episodes),
            "success_rate": sum(e["success"] for e in episodes) / len(episodes),
            "turns": sum(len(e["trace"]) for e in episodes),
            "generated_tokens": sum(
                len(t["output_ids"]) for e in episodes for t in e["trace"]
            ),
        },
    )


if __name__ == "__main__":
    main()
