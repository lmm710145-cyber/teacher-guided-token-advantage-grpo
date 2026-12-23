import webshop_search as ws

"""Full dev task evaluation with vLLM prefix reuse and parallel CPU environments."""
import argparse, concurrent.futures, json, os, time

os.environ["SFT_CPU_THREADS"] = "1"
# Keep the inference allocator identical to the validated CUDA-graph benchmark.
os.environ.pop("PYTORCH_ALLOC_CONF", None)
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
from pathlib import Path
from passk_state import Attempts, sampling_seed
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
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--attempts", type=int, required=True)
    p.add_argument("--legacy-history", action="store_true")
    p.add_argument("--eager", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    tok = tokenizer(a.size)
    task_source = a.tasks_file or DATA / a.env / f"rl_{a.split}.jsonl"
    tasks = read(task_source)
    tasks = tasks[: a.limit] if a.limit else tasks
    protocol = {
        "version": "sampled-passk-v1",
        "checkpoint": str(Path(a.checkpoint).resolve()),
        "size": a.size,
        "env": a.env,
        "split": a.split,
        "attempts": a.attempts,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": -1,
        "task_source_sha256": sha(task_source),
        "item_ids": [t["item_id"] for t in tasks],
        "max_steps": 50 if a.env == "alfworld" else 15,
        "context_limit": 8192,
        "max_new_tokens": 256,
        "seed": 42,
        "seed_rule": "sha256 task/split/attempt/turn",
        "early_stop_on_success": True,
    }
    if a.env == "webshop":
        protocol["search_order"] = ws.settings()
    manifest = out / "protocol.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == protocol, (
            "Protocol mismatch; use a new directory"
        )
    else:
        dump(manifest, protocol)
    if (out / "summary.json").exists():
        assert json.loads((out / "summary.json").read_text())["complete"]
        return
    previous = (
        json.loads((out / "task_results.json").read_text())
        if (out / "task_results.json").exists()
        else []
    )
    book = Attempts(len(tasks), a.attempts, previous)
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=a.checkpoint,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.85,
        max_num_seqs=64,
        max_num_batched_tokens=8192,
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

    def params(state):
        return SamplingParams(
            temperature=0.7,
            top_p=0.9,
            top_k=-1,
            max_tokens=256,
            stop=["\nFeedback:", "\nObservation:", "\nUser:", "\nHuman:"],
            stop_token_ids=[tok.eos_token_id, 151643],
            skip_special_tokens=False,
            seed=sampling_seed(
                a.env,
                a.split,
                state["task"]["item_id"],
                state["attempt"],
                state["steps"],
            ),
        )

    ready = time.monotonic()
    pool = EnvPool(out, a.workers if a.env == "alfworld" else min(a.workers, 4))
    prefix = read(DATA / a.env / "sft_train.jsonl")[0]["messages"][:2]
    active = {}
    records = book.records()
    max_steps = 50 if a.env == "alfworld" else 15
    generation_seconds = 0.0
    env_seconds = 0.0
    cycle = 0

    def record(s, reason):
        entry = {
            "attempt": s["attempt"],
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
        book.finish(entry)
        records.append(entry)

    try:
        while book.pending or active:
            free = [i for i in range(a.slots) if i not in active]
            requests = []
            new = []
            for slot in free:
                if not book.pending:
                    break
                index, attempt = book.pending.popleft()
                task = tasks[index]
                new.append((slot, index, task, attempt))
                requests.append(
                    {"op": "reset", "env": a.env, "slot": slot, "task": task}
                )
            if requests:
                t = time.monotonic()
                initial = pool.call_many(requests)
                env_seconds += time.monotonic() - t
                for (slot, index, task, attempt), reply in zip(new, initial):
                    active[slot] = {
                        "attempt": attempt,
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
                generated = engine.generate(
                    prompts, [params(state) for state in states], use_tqdm=False
                )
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
                    s["eos_turns"] += answer.finish_reason == "stop" and not isinstance(
                        answer.stop_reason, str
                    )
                    s["boundary_turns"] += isinstance(answer.stop_reason, str)
                    s["tokens"] += sum(i not in [tok.eos_token_id, 151643] for i in ids)
                    s["steps"] += 1
                    s["length_hits"] += answer.finish_reason == "length"
                    s["invalid"] += not bool(action)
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
                    **book.metrics(),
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
        **protocol,
        **book.metrics(),
        "backend": "vllm",
        "seconds": time.monotonic() - start,
        "rollout_seconds": duration,
        "engine_startup_seconds": ready - start,
        "generation_seconds": generation_seconds,
        "environment_seconds": env_seconds,
        "context_limit_failures": sum(
            r["stop_reason"] == "context_limit" for r in records
        ),
        "generation_limit_turns": sum(r["generation_limit_turns"] for r in records),
        "mean_first_attempt_reward": sum(rows[0]["reward"] for rows in book.by_task)
        / len(tasks),
        "mean_attempt_steps": sum(r["steps"] for r in records) / len(records),
        "mean_attempt_tokens": sum(r["generated_tokens"] for r in records)
        / len(records),
        "total_turns": sum(r["steps"] for r in records),
        "eos_turns": sum(r["eos_turns"] for r in records),
        "prompt_token_ids_verified": True,
        "complete": all(book.done(i) for i in range(len(tasks))),
        "attempts_saved_by_early_stop": len(tasks) * a.attempts - len(records),
        "timing_note": "Timings describe current process; attempt records may include resumed work",
    }
    assert result["complete"]
    dump(out / "summary.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
