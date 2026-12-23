import webshop_search as ws
import argparse
import gc
import json
import time
import torch
from common import ROOT, collate, tokenizer, load_model, optimizer, loss_sum, dump

p = argparse.ArgumentParser()
p.add_argument("--size", required=True)
p.add_argument("--env", required=True)
p.add_argument("--micro", required=True, type=int)
p.add_argument("--accumulate", type=int, default=1)
p.add_argument("--iterations", type=int, default=2)
args = p.parse_args()
tok = tokenizer(args.size)
rows = json.loads(ws.prepared(args.env, "train").read_text())
rows.sort(key=lambda r: len(r["input_ids"]), reverse=True)
result = {
    "size": args.size,
    "env": args.env,
    "micro_batch": args.micro,
    "stress_sequence_lengths": [len(r["input_ids"]) for r in rows[: args.micro]],
    "success": False,
    "accumulation_steps": args.accumulate,
}
try:
    model = load_model(args.size)
    opt = optimizer(model)
    total = sum(p.numel() for p in model.parameters())
    result.update(
        total_parameters=total,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    )
    times = []
    torch.cuda.reset_peak_memory_stats()
    # Real updates initialize Adam states; the third pass measures steady state.
    for i in range(args.iterations):
        began = time.monotonic()
        opt.zero_grad(set_to_none=True)
        batch = collate(rows[: args.micro], tok)
        n = sum(r["target_tokens"] for r in rows[: args.micro])
        for _ in range(args.accumulate):
            loss = loss_sum(model, batch) / (n * args.accumulate)
            assert torch.isfinite(loss)
            loss.backward()
            opt.accumulate_grad()
        norm = opt.clip_grad_norm_(1.0)
        assert torch.isfinite(norm) and norm > 0
        opt.step()
        torch.cuda.synchronize()
        times.append(time.monotonic() - began)
        del batch, loss
    result.update(
        success=True,
        step_seconds=times,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        total_vram_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
    )
except (torch.OutOfMemoryError, RuntimeError) as exc:
    result["error"] = str(exc)
finally:
    dump(
        ROOT
        / "probes-master"
        / f"{args.size}_{args.env}_mb{args.micro}_acc{args.accumulate}.json",
        result,
    )
    print(json.dumps(result), flush=True)
