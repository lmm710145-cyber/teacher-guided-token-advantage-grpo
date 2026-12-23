from pathlib import Path
import sys, json, random, re, collections

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, DATA, encode, tokenizer, sha, dump
import webshop_search as ws

out = ws.folder()
out.mkdir(exist_ok=True, parents=True)
tok = tokenizer()
assert tok.get_vocab() == tokenizer("4B").get_vocab()
audit = {"search_order": ws.settings()}
for part, size in [("train", 991), ("dev", 391)]:
    src = DATA / "webshop" / f"sft_{part}.jsonl"
    raw = [json.loads(k) for k in src.open()]
    orig = json.loads((ROOT / "prepared" / f"webshop_{part}.json").read_text())
    assert len(raw) == size == len(orig)
    rows = []
    enc = []
    ranks = []
    nr = 0
    pages = 0
    actions = 0
    for r, old in zip(raw, orig):
        assert old["item_id"] == r["item_id"]
        z = ws.transform(r)
        assert z == ws.transform(r)
        rank = 0
        for i, (m, n) in enumerate(zip(r["messages"], z["messages"])):
            assert (m["role"], m.get("loss")) == (n["role"], n.get("loss"))
            if m["role"] == "assistant":
                assert (
                    m["content"].split("Action:")[-1]
                    == n["content"].split("Action:")[-1]
                )
                nr += int(m != n)
                actions += int("Action:" in m["content"])
                continue
            if not ws.parse_page(m["content"]):
                assert m == n
                continue
            a, b, k = ws.parse_page(m["content"])
            aa, bb, kk = ws.parse_page(n["content"])
            assert (a, sorted(b), k) == (aa, sorted(bb), kk)
            pages += 1
            y = z["messages"][i + 1]["content"]
            match = re.search(r"(?im)^click\[([a-z0-9]{10})\]", y)
            if match:
                pos = [x[0] for x in bb].index(match[1].upper()) + 1
                assert all(v.lower() == ws.WORDS[pos - 1] for v in ws.RANK.findall(y))
                if i == 4:
                    rank = pos
        ranks.append(rank)
        rows.append(z)
        enc.append(encode(z, tok))
    assert pages == {"train": 1009, "dev": 395}[part]
    assert max(len(x["input_ids"]) for x in enc) < 8192
    output = out / src.name
    output.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    dump(ws.prepared("webshop", part), enc)
    order = list(range(size))
    random.Random(42).shuffle(order)
    audit[part] = dict(
        n=size,
        actions=actions,
        pages=pages,
        edited_rank_descriptions=nr,
        raw_sha=sha(src),
        sha=sha(output),
        prepared_sha=sha(ws.prepared("webshop", part)),
        max_length=max(len(x["input_ids"]) for x in enc),
        rank_counts=dict(collections.Counter(ranks)),
        first_half_rank_counts=dict(
            collections.Counter(ranks[i] for i in order[: size // 2])
        ),
    )
    print(part, audit[part], flush=True)
dump(out / "audit.json", audit)
