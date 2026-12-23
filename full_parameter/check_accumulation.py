import torch
from master_optimizer import MasterAdamW8bit
from common import ROOT, dump

m = torch.nn.Linear(64, 64, bias=True, device="cuda", dtype=torch.bfloat16)
o = MasterAdamW8bit(m)
expected = [
    torch.zeros_like(p, device="cpu", dtype=torch.float32) for p in m.parameters()
]
for value in [0.1, 0.0001, -0.03]:
    for p, e in zip(m.parameters(), expected):
        p.grad = torch.full_like(p, value)
        e.add_(p.grad.cpu().float())
    o.accumulate_grad()
assert all(p.grad is None for p in m.parameters())
assert all(torch.equal(a, b) for a, b in zip(o.accumulated, expected))
n = o.clip_grad_norm_(1.0)
assert torch.isfinite(n)
assert abs(sum(g.square().sum().item() for g in o.accumulated) ** 0.5 - 1) < 1e-5
o.step()
before = [id(p) for p in m.parameters()]
m.cpu()
m.cuda()
assert before == [id(p) for p in m.parameters()]
assert all(a is b for a, b in zip(m.parameters(), o.model_parameters))
dump(
    ROOT / "diagnostics-20261208/accumulation_check.json",
    {
        "fp32_accumulation_exact": True,
        "global_clip_norm": float(n),
        "cpu_gpu_model_roundtrip_parameter_identity": True,
        "passed": True,
    },
)
print("FP32 gradient accumulation, clipping, model offload verified")
