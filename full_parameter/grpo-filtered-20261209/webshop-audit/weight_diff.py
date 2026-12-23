from pathlib import Path
import json, math, time
import torch
from safetensors import safe_open

r = Path(__file__).resolve().parents[1]
c = json.loads((r / "webshop-1.7B/config.json").read_text())
base = Path(c["parent_checkpoint"])
new = r / "webshop-1.7B/best"
torch.set_num_threads(8)


def mapping(p):
    idx = p / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    with safe_open(p / "model.safetensors", framework="pt") as f:
        return {k: "model.safetensors" for k in f.keys()}


a, b = mapping(base), mapping(new)
assert a.keys() == b.keys()
total = changed = 0
delta2 = base2 = absdelta = 0.0
maxdelta = 0.0
tensors = []
for key in a:
    with safe_open(base / a[key], framework="pt") as f:
        x = f.get_tensor(key).reshape(-1)
    with safe_open(new / b[key], framework="pt") as f:
        y = f.get_tensor(key).reshape(-1)
    count = 0
    for i in range(0, x.numel(), 2**20):
        xx = x[i : i + 2**20].float()
        yy = y[i : i + 2**20].float()
        d = yy - xx
        count += int((d != 0).sum())
        delta2 += float(d.double().square().sum())
        base2 += float(xx.double().square().sum())
        absdelta += float(d.double().abs().sum())
        maxdelta = max(maxdelta, float(d.abs().max()))
    total += x.numel()
    changed += count
    tensors.append({"name": key, "parameters": x.numel(), "changed": count})
report = {
    "checkpoint": str(new),
    "base": str(base),
    "parameters": total,
    "changed_values": changed,
    "changed_fraction": changed / total,
    "relative_l2": math.sqrt(delta2 / base2),
    "mean_absolute_change": absdelta / total,
    "maximum_absolute_change": maxdelta,
    "tensor_counts": tensors,
}
(Path(__file__).parent / "weight-diff-1.7B.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print({k: v for k, v in report.items() if k != "tensor_counts"})
