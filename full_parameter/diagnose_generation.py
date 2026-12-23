import argparse, json, time, torch
from common import ROOT, DATA, MODELS, read, render, tokenizer, dump
from transformers import AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--name", required=True)
p.add_argument("--strip-history", action="store_true")
a = p.parse_args()
t = tokenizer("4B")
t.padding_side = "left"
rows = read(DATA / "alfworld/sft_dev.jsonl")[:4]
prompts = []
meta = []
for row in rows:
    if a.strip_history:
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                msg["content"] = msg["content"].strip()
    for count in [3, 7, 11]:
        if len(row["messages"]) <= count:
            continue
        prompts.append(render(row["messages"][:count], True))
        meta.append({"item_id": row["item_id"], "prefix_messages": count})
m = (
    AutoModelForCausalLM.from_pretrained(
        a.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    .cuda()
    .eval()
)
x = t(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
start = time.monotonic()
with torch.inference_mode():
    y = m.generate(
        **x,
        do_sample=False,
        max_new_tokens=256,
        use_cache=True,
        pad_token_id=t.pad_token_id,
        eos_token_id=t.eos_token_id,
        logits_to_keep=1,
    )
results = []
for info, ids in zip(meta, y[:, x.input_ids.shape[1] :].tolist()):
    n = ids.index(t.eos_token_id) if t.eos_token_id in ids else len(ids)
    results.append(
        {
            **info,
            "tokens": n,
            "eos": n < len(ids),
            "text": t.decode(ids[:n], skip_special_tokens=False),
            "tail_ids": ids[max(0, n - 15) : n + 1],
        }
    )
dump(
    ROOT / "diagnostics-20261208" / f"generations-{a.name}.json",
    {"seconds": time.monotonic() - start, "results": results},
)
for r in results:
    print(json.dumps(r, ensure_ascii=False), flush=True)
