import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from common import loss_sum, ROOT, dump

torch.manual_seed(42)
c = Qwen3Config(
    vocab_size=512,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    tie_word_embeddings=True,
    max_position_embeddings=128,
    attention_dropout=0.0,
)
m = Qwen3ForCausalLM(c)
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
m.train()
x = torch.randint(10, 500, (2, 48))
labels = x.clone()
labels[:, :10] = -100
labels[0, -1] = x[0, -1] = 7
labels[1, -4] = x[1, -4] = 7
labels[1, -3:] = -100
mask = torch.ones_like(x)
mask[1, -3:] = 0
b = {"input_ids": x, "labels": labels, "attention_mask": mask}
n = (labels[:, 1:] != -100).sum()
ref = m(**b, use_cache=False).loss * n
ref.backward()
grad = [p.grad.clone() for p in m.parameters()]
m.zero_grad(set_to_none=True)
actual = loss_sum(m, b)
actual.backward()
error = max((p.grad - g).abs().max().item() for p, g in zip(m.parameters(), grad))
assert torch.allclose(ref, actual, rtol=1e-6, atol=1e-5), (ref, actual)
assert error < 5e-5, error
dump(
    ROOT / "diagnostics-20261208/loss_gradient_check.json",
    {
        "reference_nll_sum": ref.item(),
        "custom_nll_sum": actual.item(),
        "max_gradient_abs_error": error,
        "tied_embeddings": True,
        "checkpointing": True,
        "masked_padding_and_prompt": True,
        "passed": True,
    },
)
print("Full loss and all parameter gradients match standard causal LM reference", error)
