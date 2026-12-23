import webshop_search as ws
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT.parent / "autodl-export-20261207"
DATA = BACKUP / "resplit-80-10-10-sft30-rl70-seed42"
MODELS = BACKUP / "restored/qwen3-agent-benchmarks/models"
THINK = "<think>\n\n</think>\n\n"
torch.set_num_threads(int(os.environ.get("SFT_CPU_THREADS", "8")))


def read(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def event(path, value):
    value = {"time": time.time(), **value}
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    print(json.dumps(value, ensure_ascii=False), flush=True)


def tokenizer(size="1.7B"):
    tok = AutoTokenizer.from_pretrained(MODELS / f"Qwen3-{size}", local_files_only=True)
    tok.pad_token_id = tok.eos_token_id
    tok.chat_template = (ROOT / "chat_template.jinja").read_text()
    return tok


def render(messages, generation=False):
    # Fixed ChatML serialization used identically in SFT and online evaluation.
    text = ""
    for message in messages:
        text += "<|im_start|>" + message["role"] + "\n"
        if message["role"] == "assistant":
            text += THINK
        text += message["content"] + "<|im_end|>\n"
    if generation:
        text += "<|im_start|>assistant\n" + THINK
    return text


def encode(row, tok):
    ids, labels = [], []
    for message in row["messages"]:
        prefix = "<|im_start|>" + message["role"] + "\n"
        if message["role"] == "assistant":
            prefix += THINK
        prefix_ids = tok.encode(prefix, add_special_tokens=False)
        body = tok.encode(message["content"] + "<|im_end|>", add_special_tokens=False)
        tail = tok.encode("\n", add_special_tokens=False)
        ids += prefix_ids + body + tail
        trainable = message["role"] == "assistant" and message.get("loss") is True
        labels += (
            [-100] * len(prefix_ids)
            + (body if trainable else [-100] * len(body))
            + [-100] * len(tail)
        )
    assert ids == tok.encode(render(row["messages"]), add_special_tokens=False), row[
        "item_id"
    ]
    assert len(ids) == len(labels) and any(x != -100 for x in labels)
    return {
        "item_id": row["item_id"],
        "input_ids": ids,
        "labels": labels,
        "target_tokens": sum(x != -100 for x in labels),
    }


def dataset(env, split, tok):
    rows = read(DATA / env / f"sft_{split}.jsonl")
    return [encode(ws.transform(row) if env == "webshop" else row, tok) for row in rows]


def collate(rows, tok, device="cuda"):
    length = ((max(len(r["input_ids"]) for r in rows) + 7) // 8) * 8
    ids = torch.full((len(rows), length), tok.pad_token_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        ids[i, :n] = torch.tensor(row["input_ids"])
        labels[i, :n] = torch.tensor(row["labels"])
        mask[i, :n] = 1
    return {
        k: v.to(device)
        for k, v in {"input_ids": ids, "labels": labels, "attention_mask": mask}.items()
    }


def load_model(size, training=True):
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        MODELS / f"Qwen3-{size}",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda")
    model.config.use_cache = False
    if training:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.train(training)
    assert all(p.requires_grad for p in model.parameters())
    return model


def optimizer(model, lr=1e-5):
    from master_optimizer import MasterAdamW8bit

    return MasterAdamW8bit(model, lr=lr)


def loss_sum(model, batch):
    hidden = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state[:, :-1]
    labels = batch["labels"][:, 1:]
    selected = labels != -100
    hidden, labels = hidden[selected], labels[selected]
    total = hidden.new_zeros((), dtype=torch.float32)

    # Recompute small output-head chunks in backward instead of retaining full-vocabulary logits.
    def head_loss(h, weight, target):
        return F.cross_entropy(F.linear(h, weight).float(), target, reduction="sum")

    for start in range(0, len(labels), 128):
        h, target = hidden[start : start + 128], labels[start : start + 128]
        if torch.is_grad_enabled():
            total = total + checkpoint(
                head_loss, h, model.lm_head.weight, target, use_reentrant=False
            )
        else:
            total = total + head_loss(h, model.lm_head.weight, target)
    return total


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    tok = tokenizer()
    other = tokenizer("4B")
    assert tok.get_vocab() == other.get_vocab()
    summary = {
        "serialization": "fixed ChatML with masked empty-think prefix on every assistant turn",
        "truncation": False,
        "source_hashes": {},
        "datasets": {},
    }
    for env in ("alfworld", "webshop"):
        summary["datasets"][env] = {}
        for split in ("train", "dev"):
            rows = dataset(env, split, tok)
            summary["datasets"][env][split] = {
                "trajectories": len(rows),
                "total_tokens": sum(len(r["input_ids"]) for r in rows),
                "supervised_tokens": sum(r["target_tokens"] for r in rows),
                "max_length": max(len(r["input_ids"]) for r in rows),
            }
            summary["source_hashes"][f"{env}/sft_{split}.jsonl"] = sha(
                DATA / env / f"sft_{split}.jsonl"
            )
            dump(ws.prepared(env, split), rows)
    summary["webshop_search"] = ws.settings()
    dump(
        (ws.folder() if ws.settings()["mode"] == "shuffled" else ROOT)
        / "data_audit.json",
        summary,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    prepare()
