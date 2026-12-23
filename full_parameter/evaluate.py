import webshop_search as ws
import json, math, os, re, subprocess, time
from pathlib import Path
import torch
from common import ROOT, DATA, read, render, collate, loss_sum, event, dump


class Bridge:
    def __init__(self, log):
        self.log = open(log, "a")
        self.proc = subprocess.Popen(
            [
                (ROOT / "bench-python.txt").read_text().strip()
                if (ROOT / "bench-python.txt").exists()
                else str(ROOT / "env/bin/python"),
                "-u",
                str(ROOT / "env_worker.py"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        )

    def call(self, **request):
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Environment worker exited; see worker log")
        value = json.loads(line)
        if not value.pop("ok"):
            raise RuntimeError(value["error"])
        return value

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=15)
        self.log.close()


def parse_turn(text):
    # The interaction protocol permits exactly one action per assistant turn.
    # Never execute a later action from a hallucinated continuation of the scene.
    match = re.search(r"(?im)^[ \t]*Action[ \t]*:[ \t\r\n]*", text)
    if not match:
        return "", text, 0
    tail = text[match.end() :]
    line = tail.splitlines()[0] if tail else ""
    end = match.end() + len(line)
    return line.strip(), text[:end], len(text) - end


def parse_action(text):
    return parse_turn(text)[0]


@torch.inference_mode()
def offline(model, tok, env, micro):
    rows = json.loads(ws.prepared(env, "dev").read_text())
    total = 0.0
    n = 0
    began = time.monotonic()
    for i in range(0, len(rows), micro):
        chunk = rows[i : i + micro]
        batch = collate(chunk, tok)
        total += loss_sum(model, batch).item()
        n += sum(r["target_tokens"] for r in chunk)
    return {
        "nll": total / n,
        "perplexity": math.exp(total / n),
        "supervised_tokens": n,
        "trajectories": len(rows),
        "seconds": time.monotonic() - began,
    }


@torch.inference_mode()
def online(model, tok, env, out, limit=None, batch_size=32):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = read(DATA / env / "rl_dev.jsonl")
    if limit:
        tasks = tasks[:limit]
    prefix = read(DATA / env / "sft_train.jsonl")[0]["messages"][:2]
    bridge = Bridge(out / "environment.log")
    records = []
    max_steps = 50 if env == "alfworld" else 15
    began = time.monotonic()
    oldpadding = tok.padding_side
    tok.padding_side = "left"
    try:
        for offset in range(0, len(tasks), batch_size):
            chunk = tasks[offset : offset + batch_size]
            states = []
            for slot, task in enumerate(chunk):
                initial = bridge.call(op="reset", env=env, slot=slot, task=task)
                states.append(
                    {
                        "task": task,
                        "slot": slot,
                        "messages": [dict(x) for x in prefix]
                        + [{"role": "user", "content": initial["observation"]}],
                        "done": False,
                        "reward": 0.0,
                        "steps": 0,
                        "invalid_format": 0,
                        "generated_tokens": 0,
                        "stop_reason": "step_limit",
                    }
                )
            for turn in range(max_steps):
                active = [s for s in states if not s["done"]]
                if not active:
                    break
                valid = []
                prompts = []
                for s in active:
                    prompt = render(s["messages"], generation=True)
                    if len(tok.encode(prompt, add_special_tokens=False)) + 256 > 8192:
                        s.update(done=True, stop_reason="context_limit")
                        continue
                    valid.append(s)
                    prompts.append(prompt)
                if not valid:
                    break
                cursor = 0
                while cursor < len(valid):
                    end = cursor
                    longest = 0
                    while end < len(valid):
                        candidate = max(
                            longest,
                            len(tok.encode(prompts[end], add_special_tokens=False))
                            + 256,
                        )
                        if end > cursor and candidate * (end - cursor + 1) > 32768:
                            break
                        longest = candidate
                        end += 1
                    group_states = valid[cursor:end]
                    group_prompts = prompts[cursor:end]
                    cursor = end
                    inputs = tok(
                        group_prompts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    ).to("cuda")
                    outputs = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=256,
                        use_cache=True,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        logits_to_keep=1,
                    )
                    for s, ids in zip(
                        group_states, outputs[:, inputs.input_ids.shape[1] :]
                    ):
                        text = tok.decode(ids, skip_special_tokens=True).strip()
                        action = parse_action(text)
                        s["generated_tokens"] += int((ids != tok.pad_token_id).sum())
                        s["steps"] += 1
                        if not action:
                            s["invalid_format"] += 1
                        reply = bridge.call(
                            op="step",
                            env=env,
                            slot=s["slot"],
                            action=action or "invalid_action",
                        )
                        s["reward"] = max(s["reward"], reply["reward"])
                        s["done"] = reply["done"] or s["reward"] >= 1 - 1e-8
                        if s["done"]:
                            s["stop_reason"] = "environment_done"
                        s["messages"] += [
                            {"role": "assistant", "content": text},
                            {"role": "user", "content": reply["observation"]},
                        ]
                    del inputs, outputs
            for s in states:
                records.append(
                    {
                        "item_id": s["task"]["item_id"],
                        "reward": s["reward"],
                        "success": s["reward"] >= 1 - 1e-8,
                        **{
                            k: s[k]
                            for k in (
                                "steps",
                                "invalid_format",
                                "generated_tokens",
                                "stop_reason",
                            )
                        },
                    }
                )
            dump(out / "task_results.json", records)
            event(
                out / "progress.jsonl",
                {
                    "completed": len(records),
                    "total": len(tasks),
                    "successes": sum(r["success"] for r in records),
                    "elapsed_seconds": time.monotonic() - began,
                },
            )
            bridge.call(op="close")
    finally:
        tok.padding_side = oldpadding
        bridge.close()
    result = {
        "tasks": len(records),
        "successes": sum(r["success"] for r in records),
        "success_rate": sum(r["success"] for r in records) / len(records),
        "mean_reward": sum(r["reward"] for r in records) / len(records),
        "mean_steps": sum(r["steps"] for r in records) / len(records),
        "seconds": time.monotonic() - began,
        "max_steps": max_steps,
        "max_new_tokens": 256,
        "context_limit": 8192,
        "greedy": True,
        "batch_size": batch_size,
        "batch_token_budget": 32768,
        "context_limit_failures": sum(
            r["stop_reason"] == "context_limit" for r in records
        ),
    }
    if env == "webshop":
        result.update(search_order=ws.settings())
    dump(out / "summary.json", result)
    return result
