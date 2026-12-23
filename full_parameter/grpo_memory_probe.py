import argparse, json, gc, time
from pathlib import Path
import torch
from train_grpo_full import load
from grpo_core_full import logps
from common import dump

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
c = json.loads(a.config.read_text())
model = load(c["parent_checkpoint"], True).cuda()
records = []
for batch, length in (
    [(6, 8192), (12, 4096), (24, 2048)]
    if c["size"] == "4B"
    else [(8, 8192), (16, 4096), (32, 2048)]
):
    model.train()
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    features = [
        {
            "input_ids": [151644]
            + [1000 + i % 1000 for i in range(length - 2)]
            + [151645],
            "positions": list(range(7, length, 8)),
        }
        for _ in range(batch)
    ]
    try:
        values, _ = logps(model, features)
        objective = -values.mean()
        objective.backward()
        torch.cuda.synchronize()
        assert torch.isfinite(objective)
        records.append(
            {
                "batch": batch,
                "length": length,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "seconds": time.monotonic() - t,
                "ok": True,
            }
        )
        del values, objective
    except torch.cuda.OutOfMemoryError:
        records.append({"batch": batch, "length": length, "ok": False})
    finally:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
    dump(a.out, records)
    print(records, flush=True)
assert all(r["ok"] and r["peak_allocated_gib"] < 29.0 for r in records)
