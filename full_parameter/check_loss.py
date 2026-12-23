import json, torch
from common import *

model = load_model("1.7B")
model.eval()
tok = tokenizer()
row = json.loads((ROOT / "prepared/alfworld_train.json").read_text())[0]
# Short prefix with supervised tokens; compare exact label masking to standard causal CE.
end = next(i for i, x in enumerate(row["labels"]) if x != -100) + 12
row = {**row, "input_ids": row["input_ids"][:end], "labels": row["labels"][:end]}
batch = collate([row], tok)
n = int((batch["labels"][:, 1:] != -100).sum())
with torch.no_grad():
    a = loss_sum(model, batch) / n
    output = model(**batch)
    b = output.loss
    assert torch.allclose(a, b, atol=2e-5, rtol=2e-5), (a, b)
    del output
model.train()
opt = optimizer(model)
for iteration in range(2):
    opt.zero_grad(set_to_none=True)
    loss = loss_sum(model, batch) / n
    loss.backward()
    opt.step()
    for state in opt.state.values():
        for key, val in state.items():
            if torch.is_tensor(val):
                state[key] = val.cpu()
    for state in opt.state.values():
        for key, val in state.items():
            if torch.is_tensor(val):
                state[key] = val.cuda()
dump(
    ROOT / "correctness_check.json",
    {
        "custom_nll": a.item(),
        "transformers_nll": b.item(),
        "masked_tokens": n,
        "optimizer_cpu_gpu_roundtrip_updates": 2,
        "passed": True,
    },
)
