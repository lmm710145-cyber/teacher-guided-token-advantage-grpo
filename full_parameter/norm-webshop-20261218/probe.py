from pathlib import Path as P
import sys, os, statistics as st, json, math
import torch

HERE = P(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train_grpo_filtered import load
from tokenizers import Tokenizer
from token_support import teacher_support
from normalize import normalize, conditional_stats


def read(p):
    return json.loads(p.read_text())


base = HERE / "probe_data"
old = HERE.parent / "mixed8-20261216/token64-webshop-1.7B"
c = read(old / "config.json")
hist = read(base / "history.json")
pivots = read(base / "pivots.json")
tok = Tokenizer.from_file(str(old / "best/tokenizer.json"))
records = []
with torch.inference_mode():
    teacher = load(c["teacher_checkpoint"], False).cuda()
    student = load(old / "best", False).cuda()
    for v in pivots:
        rec = hist[v["i"]][1]
        ids = rec["ids"]
        toks = [tok.decode([u]) for u in ids]
        pos = "".join(toks).index(v["chosen"]) + next(
            j for j in range(len(v["target"])) if v["target"][j] != v["chosen"][j]
        )
        idx = next(j for j in range(len(toks)) if len("".join(toks[: j + 1])) > pos)
        x = torch.tensor([rec["prompt"] + ids], device="cuda")

        def logits(m):
            return m.lm_head(
                m.model(input_ids=x, use_cache=False).last_hidden_state[
                    :, len(rec["prompt"]) + idx - 1
                ]
            ).float()

        z = logits(teacher)
        u = logits(student)
        k, p, r, hit = teacher_support(z, torch.tensor([ids[idx]], device="cuda"), 64)
        b, sd = conditional_stats(u, k, p)
        raw = r - b
        assert abs(raw.item() - v["adv"]) < 1e-5
        n, cap = normalize(raw, sd, 0.01, 3.0)
        records.append(
            dict(
                item_id=v["i"],
                raw=raw.item(),
                sd=sd.item(),
                normalized=n.item(),
                student=v["student"],
                teacher=v["teacher"],
            )
        )

    def stats(x):
        return dict(
            median_abs=st.median(map(abs, x)),
            negative=sum(y < 0 for y in x),
            positive=sum(y > 0 for y in x),
            zeros=x.count(0),
            below_001=sum(abs(y) < 0.001 for y in x),
        )

    # For a batch-based alternative, use the recorded teacher advantages on both
    # initial turns of these same 34 replayed tasks, without fitting on dev.
    scores = read(base / "scores.json")
    vals = [x for turns in scores.values() for turn in turns for x in turn["adv"]]
    rms = max(0.01, math.sqrt(st.mean(x * x for x in vals)))
    for x in records:
        x["pooled_proxy"] = min(3.0, max(-3.0, x["raw"] / rms))
    summary = {
        k: stats([x[k] for x in records]) for k in ["raw", "normalized", "pooled_proxy"]
    }
    summary.update(
        count=len(records), floor=sum(x["sd"] < 0.01 for x in records), pooled_rms=rms
    )
    print(summary, flush=True)
    (HERE / "probe_results.json").write_text(
        json.dumps(dict(summary=summary, records=records), indent=2)
    )
