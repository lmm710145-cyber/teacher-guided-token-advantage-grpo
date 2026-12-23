import argparse, json, time, os
from pathlib import Path
from common import ROOT, DATA, read, render, tokenizer, dump
from evaluate import Bridge, parse_action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["hf", "vllm"], required=True)
    p.add_argument("--mode", choices=["legacy", "preserve"], default="legacy")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--turns", type=int, default=15)
    p.add_argument("--checkpoint", default=str(ROOT / "runs/alfworld-Qwen3-4B/latest"))
    a = p.parse_args()
    out = ROOT / "diagnostics-20261208" / f"rollout-{a.backend}-{a.mode}"
    out.mkdir(exist_ok=True)
    t = tokenizer("4B")
    t.padding_side = "left"
    start = time.monotonic()
    if a.backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                a.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .cuda()
            .eval()
        )

        def generate(prompts):
            x = t(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to("cuda")
            with torch.inference_mode():
                y = model.generate(
                    **x,
                    do_sample=False,
                    max_new_tokens=256,
                    use_cache=True,
                    pad_token_id=t.pad_token_id,
                    eos_token_id=t.eos_token_id,
                    logits_to_keep=1,
                )
            result = []
            for ids in y[:, x.input_ids.shape[1] :].tolist():
                end = ids.index(t.eos_token_id) if t.eos_token_id in ids else len(ids)
                result.append(
                    (t.decode(ids[:end], skip_special_tokens=True), end, end < len(ids))
                )
            return result
    else:
        from vllm import LLM, SamplingParams

        model = LLM(
            model=a.checkpoint,
            dtype="bfloat16",
            max_model_len=8192,
            gpu_memory_utilization=0.85,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            enable_prefix_caching=True,
            enforce_eager=True,
            generation_config="vllm",
            seed=42,
        )
        sp = SamplingParams(
            temperature=0,
            max_tokens=256,
            stop_token_ids=[t.eos_token_id],
            skip_special_tokens=False,
        )

        def generate(prompts):
            outputs = model.generate(prompts, sp, use_tqdm=False)
            return [
                (
                    t.decode(o.outputs[0].token_ids, skip_special_tokens=True),
                    len(o.outputs[0].token_ids)
                    - (o.outputs[0].token_ids[-1] == t.eos_token_id),
                    o.outputs[0].finish_reason == "stop",
                )
                for o in outputs
            ]

    ready = time.monotonic()
    bridge = Bridge(out / "env.log")
    rows = read(DATA / "alfworld/rl_dev.jsonl")[: a.limit]
    prefix = read(DATA / "alfworld/sft_train.jsonl")[0]["messages"][:2]
    states = []
    stats = []
    try:
        for slot, task in enumerate(rows):
            reply = bridge.call(op="reset", env="alfworld", slot=slot, task=task)
            states.append(
                {
                    "task": task,
                    "slot": slot,
                    "messages": [dict(m) for m in prefix]
                    + [{"role": "user", "content": reply["observation"]}],
                    "done": False,
                    "reward": 0.0,
                }
            )
        for turn in range(a.turns):
            active = [s for s in states if not s["done"]]
            prompts = [render(s["messages"], True) for s in active]
            if not active:
                break
            if max(len(t.encode(x)) for x in prompts) + 256 > 8192:
                break
            began = time.monotonic()
            outputs = generate(prompts)
            elapsed = time.monotonic() - began
            for s, (text, n, eos) in zip(active, outputs):
                action = parse_action(text)
                reply = bridge.call(
                    op="step",
                    env="alfworld",
                    slot=s["slot"],
                    action=action or "invalid_action",
                )
                row = {
                    "turn": turn,
                    "slot": s["slot"],
                    "tokens": n,
                    "eos": eos,
                    "action": action,
                    "reward": reply["reward"],
                    "nothing_happened": "Nothing happens" in reply["observation"]
                    or "Nothing happened" in reply["observation"],
                    "prompt_tokens": len(t.encode(render(s["messages"], True))),
                }
                if n > 100:
                    row["long_output_excerpt"] = text[:1000]
                    row["tail"] = repr(text[-200:])
                stats.append(row)
                s["done"] = reply["done"]
                s["reward"] = max(s["reward"], reply["reward"])
                s["messages"] += [
                    {
                        "role": "assistant",
                        "content": text.strip() if a.mode == "legacy" else text,
                    },
                    {"role": "user", "content": reply["observation"]},
                ]
            print(
                json.dumps(
                    {
                        "turn": turn,
                        "active": len(active),
                        "seconds": elapsed,
                        "tokens": [n for _, n, _ in outputs],
                        "actions": [parse_action(x) for x, _, _ in outputs],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            dump(out / "turns.json", stats)
    finally:
        bridge.close()
    dump(
        out / "summary.json",
        {
            "backend": a.backend,
            "mode": a.mode,
            "startup_seconds": ready - start,
            "rollout_seconds": time.monotonic() - ready,
            "successes": sum(s["reward"] >= 1 for s in states),
            "tasks": len(states),
            "turns": len(stats),
            "generated_tokens": sum(x["tokens"] for x in stats),
            "eos_fraction": sum(x["eos"] for x in stats) / len(stats),
        },
    )


if __name__ == "__main__":
    main()
