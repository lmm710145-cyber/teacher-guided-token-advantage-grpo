import torch, json
from master_optimizer import MasterAdamW8bit
from common import ROOT, dump
import bitsandbytes as bnb


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.matrix = torch.nn.Parameter(
            torch.full((64, 64), 0.02, device="cuda", dtype=torch.bfloat16)
        )
        self.norm = torch.nn.Parameter(
            torch.ones(64, device="cuda", dtype=torch.bfloat16)
        )


model = Tiny()
staged = MasterAdamW8bit(model)
reference = [torch.nn.Parameter(p.detach().float().clone()) for p in model.parameters()]
ref = bnb.optim.AdamW8bit(
    [
        {"params": reference[:1], "weight_decay": 0.01},
        {"params": reference[1:], "weight_decay": 0.0},
    ],
    lr=1e-5,
    betas=(0.9, 0.95),
    eps=1e-8,
)
for step in range(5):
    for p, q in zip(model.parameters(), reference):
        p.grad = torch.full_like(p, 0.1 * (step + 1))
        q.grad = p.grad.float().clone()
    staged.step()
    ref.step()
    for master, q, p in zip(staged.masters, reference, model.parameters()):
        assert torch.equal(master, q.cpu()), (master - q.cpu()).abs().max()
        assert torch.equal(p, q.to(torch.bfloat16))
    staged.zero_grad()
    ref.zero_grad(set_to_none=True)
# State round trip must preserve FP32 masters, 8-bit moments, and step counters.
saved = staged.state_dict()
reloaded = MasterAdamW8bit(Tiny())
reloaded.load_state_dict(saved)
assert reloaded.param_groups is reloaded.opt.param_groups
for wrapper in (staged, reloaded):
    for group in wrapper.param_groups:
        group["lr"] = 3.7e-6
assert all(g["lr"] == 3.7e-6 for g in reloaded.opt.param_groups)
for p, q in zip(model.parameters(), reloaded.model_parameters):
    p.grad = torch.full_like(p, 0.2)
    q.grad = p.grad.clone()
staged.step()
reloaded.step()
assert all(torch.equal(a, b) for a, b in zip(staged.masters, reloaded.masters))
dump(
    ROOT / "diagnostics-20261208/master_optimizer_check.json",
    {
        "resident_fp32_adam_updates_bitwise_equal": True,
        "state_roundtrip_bitwise_equal": True,
        "resumed_learning_rate_update_verified": True,
        "steps": 6,
        "master_dtype": str(staged.masters[0].dtype),
        "master_device": str(staged.masters[0].device),
    },
)
print("FP32 master optimizer matches resident FP32 reference bitwise; resume verified")
