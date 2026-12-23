import webshop_search as ws

"""Full dev task evaluation with vLLM prefix reuse and parallel CPU environments."""
import argparse, concurrent.futures, json, os, time

os.environ["SFT_CPU_THREADS"] = "1"
# Keep the inference allocator identical to the validated CUDA-graph benchmark.
os.environ.pop("PYTORCH_ALLOC_CONF", None)
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
from pathlib import Path
from common import ROOT, DATA, read, render, dump, event, tokenizer, sha
from evaluate import Bridge, parse_action, parse_turn


class EnvPool:
    def __init__(self, out, count):
        self.bridges = [Bridge(out / f"environment-{i}.log") for i in range(count)]
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=count)

    def call_many(self, requests):
        groups = [[] for _ in self.bridges]
        for i, req in enumerate(requests):
            groups[req["slot"] % len(groups)].append((i, req))

        def run(index):
            return [(i, self.bridges[index].call(**req)) for i, req in groups[index]]

        results = {}
        for result in self.pool.map(run, range(len(groups))):
            results.update(result)
        return [results[i] for i in range(len(requests))]

    def close(self):
        list(self.pool.map(lambda b: b.close(), self.bridges))
        self.pool.shutdown()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="4B")
    p.add_argument("--tasks-file", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--profile", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--legacy-history", action="store_true")
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tok = tokenizer(a.size)
    task_source = a.tasks_file or DATA / a.env / "rl_dev.jsonl"
    tasks = read(task_source)
    tasks = tasks[: a.limit] if a.limit else tasks
    from vllm import LLM, SamplingParams

    gpu_fraction = float(os.environ.get("GRPO_VLLM_GPU_FRACTION", ".85"))
    token_budget = int(os.environ.get("GRPO_VLLM_BATCHED_TOKENS", "8192"))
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
        max_num_seqs=64,
        max_num_batched_tokens=token_budget,
        enable_prefix_caching=True,
        enforce_eager=a.eager,
        generation_config="vllm",
        seed=42,
        compilation_config=(
            {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64],
            }
            if not a.eager
            else None
        ),
    )
    params = SamplingParams(
        temperature=0.0 if a.profile == "greedy" else 0.7,
        top_p=1.0 if a.profile == "greedy" else 0.8,
        top_k=-1 if a.profile == "greedy" else 20,
        max_tokens=256,
        stop=["\nFeedback:", "\nObservation:", "\nUser:", "\nHuman:"],
        stop_token_ids=[tok.eos_token_id, 151643],
        skip_special_tokens=False,
        seed=42,
    )
    ready = time.monotonic()
    pool = EnvPool(out, a.workers if a.env == "alfworld" else min(a.workers, 4))
    prefix = read(DATA / a.env / "sft_train.jsonl")[0]["messages"][:2]
    active = {}
    next_index = 0
    records = []
    max_steps = 50 if a.env == "alfworld" else 15
    generation_seconds = 0.0
    env_seconds = 0.0
    cycle = 0

    def record(s, reason):
        if a.env == "webshop":
            s.setdefault(
                "search_stats",
                dict(search_pages=0, first_item_clicks=0, product_clicks=0),
            )
        records.append(
            {
                **s.get("search_stats", {}),
                "item_id": s["task"]["item_id"],
                "task_index": s["index"],
                "reward": s["reward"],
                "success": s["reward"] >= 1 - 1e-8,
                "steps": s["steps"],
                "generated_tokens": s["tokens"],
                "generation_limit_turns": s["length_hits"],
                "invalid_format": s["invalid"],
                "max_prompt_tokens": s["max_prompt"],
                "post_action_suffixes_removed": s["discarded_suffixes"],
                "eos_turns": s["eos_turns"],
                "boundary_stop_turns": s["boundary_turns"],
                "stop_reason": reason,
            }
        )

    try:
        while next_index < len(tasks) or active:
            free = [i for i in range(a.slots) if i not in active]
            requests = []
            new = []
            for slot in free:
                if next_index >= len(tasks):
                    break
                task = tasks[next_index]
                new.append((slot, next_index, task))
                requests.append(
                    {"op": "reset", "env": a.env, "slot": slot, "task": task}
                )
                next_index += 1
            if requests:
                t = time.monotonic()
                initial = pool.call_many(requests)
                env_seconds += time.monotonic() - t
                for (slot, index, task), reply in zip(new, initial):
                    active[slot] = {
                        "slot": slot,
                        "index": index,
                        "task": task,
                        "messages": [dict(m) for m in prefix]
                        + [{"role": "user", "content": reply["observation"]}],
                        "reward": 0.0,
                        "steps": 0,
                        "tokens": 0,
                        "length_hits": 0,
                        "invalid": 0,
                        "max_prompt": 0,
                        "discarded_suffixes": 0,
                        "eos_turns": 0,
                        "boundary_turns": 0,
                    }
            states = []
            prompts = []
            for slot, s in list(active.items()):
                prompt = tok.encode(
                    render(s["messages"], True), add_special_tokens=False
                )
                n = len(prompt)
                s["max_prompt"] = max(s["max_prompt"], n)
                if n + 256 > 8192:
                    record(s, "context_limit")
                    del active[slot]
                    continue
                states.append(s)
                prompts.append({"prompt_token_ids": prompt})
            if states:
                t = time.monotonic()
                generated = engine.generate(prompts, params, use_tqdm=False)
                generation_seconds += time.monotonic() - t
                requests = []
                texts = []
                for s, output in zip(states, generated):
                    assert (
                        output.prompt_token_ids
                        == prompts[len(texts)]["prompt_token_ids"]
                    ), "Inference altered or reordered prompt token IDs"
                    answer = output.outputs[0]
                    ids = list(answer.token_ids)
                    raw = tok.decode(ids, skip_special_tokens=True)
                    action, text, discarded = parse_turn(raw)
                    s["discarded_suffixes"] += discarded > 0
                    s["eos_turns"] += answer.stop_reason in [tok.eos_token_id, 151643]
                    s["boundary_turns"] += isinstance(answer.stop_reason, str)
                    s["tokens"] += sum(i not in [tok.eos_token_id, 151643] for i in ids)
                    s["steps"] += 1
                    s["length_hits"] += answer.finish_reason == "length"
                    s["invalid"] += not bool(action)
                    if a.env == "webshop":
                        stats = s.setdefault(
                            "search_stats",
                            dict(search_pages=0, first_item_clicks=0, product_clicks=0),
                        )
                        page = ws.parse_page(s["messages"][-1]["content"])
                        if page:
                            stats["search_pages"] += 1
                            ids_on_page = [v[0] for v in page[1]]
                            selected = (
                                action[6:-1].upper()
                                if action.lower().startswith("click[")
                                else ""
                            )
                            if selected in ids_on_page:
                                stats["product_clicks"] += 1
                                stats["first_item_clicks"] += int(
                                    selected == ids_on_page[0]
                                )
                    texts.append(text.strip() if a.legacy_history else text)
                    if (
                        os.environ.get("SFT_DIAGNOSTIC_EXCERPTS") == "1"
                        and s["index"] < 2
                        and s["steps"] <= 8
                    ):
                        event(
                            out / "failure-excerpts.jsonl",
                            {
                                "task_index": s["index"],
                                "turn": s["steps"],
                                "finish_reason": answer.finish_reason,
                                "stop_reason": answer.stop_reason,
                                "action": action[:400],
                                "output_head": raw[:800],
                                "output_tail": raw[-200:],
                            },
                        )
                    requests.append(
                        {
                            "op": "step",
                            "env": a.env,
                            "slot": s["slot"],
                            "action": action or "invalid_action",
                        }
                    )
                t = time.monotonic()
                replies = pool.call_many(requests)
                env_seconds += time.monotonic() - t
                for s, text, reply in zip(states, texts, replies):
                    s["reward"] = max(s["reward"], reply["reward"])
                    s["messages"] += [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": reply["observation"]},
                    ]
                    reason = (
                        "environment_done"
                        if reply["done"] or s["reward"] >= 1 - 1e-8
                        else ("step_limit" if s["steps"] >= max_steps else None)
                    )
                    if reason:
                        record(s, reason)
                        del active[s["slot"]]
            cycle += 1
            dump(
                out / "task_results.json",
                sorted(records, key=lambda x: x["task_index"]),
            )
            event(
                out / "progress.jsonl",
                {
                    "completed": len(records),
                    "total": len(tasks),
                    "active": len(active),
                    "cycle": cycle,
                    "successes": sum(x["success"] for x in records),
                    "elapsed_seconds": time.monotonic() - ready,
                    "generation_seconds": generation_seconds,
                    "environment_seconds": env_seconds,
                    "generation_limit_turns": sum(
                        x["generation_limit_turns"] for x in records
                    )
                    + sum(s["length_hits"] for s in active.values()),
                },
            )
    finally:
        pool.close()
    duration = time.monotonic() - ready
    result = {
        "protocol": "v2-fp32master-vllm-first-action-v1",
        "backend": "vllm-0.33.0",
        "tasks": len(records),
        "successes": sum(r["success"] for r in records),
        "success_rate": sum(r["success"] for r in records) / len(records),
        "mean_reward": sum(r["reward"] for r in records) / len(records),
        "mean_steps": sum(r["steps"] for r in records) / len(records),
        "mean_generated_tokens": sum(r["generated_tokens"] for r in records)
        / len(records),
        "seconds": time.monotonic() - start,
        "rollout_seconds": duration,
        "engine_startup_seconds": ready - start,
        "generation_seconds": generation_seconds,
        "environment_seconds": env_seconds,
        "context_limit_failures": sum(
            r["stop_reason"] == "context_limit" for r in records
        ),
        "generation_limit_turns": sum(r["generation_limit_turns"] for r in records),
        "max_steps": max_steps,
        "max_new_tokens": 256,
        "context_limit": 8192,
        "greedy": a.profile == "greedy",
        "slots": a.slots,
        "environment_workers": len(pool.bridges),
        "prefix_caching": True,
        "history_whitespace_preserved": not a.legacy_history,
        "action_boundary": "first action only; stop before generated environment feedback",
        "post_action_suffixes_removed": sum(
            r["post_action_suffixes_removed"] for r in records
        ),
    }
    if a.env == "webshop":
        result.update(
            search_order=ws.settings(),
            search_pages=sum(x["search_pages"] for x in records),
            first_item_clicks=sum(x["first_item_clicks"] for x in records),
            product_clicks=sum(x["product_clicks"] for x in records),
        )
    result.update(
        total_turns=sum(r["steps"] for r in records),
        eos_turns=sum(r["eos_turns"] for r in records),
        boundary_stop_turns=sum(r["boundary_stop_turns"] for r in records),
        prompt_token_ids_verified=True,
        task_source=str(task_source),
        task_source_sha256=sha(task_source),
        requested_tasks=len(tasks),
        complete=len(records) == len(tasks),
    )
    dump(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
