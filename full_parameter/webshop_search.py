"""WebShop result order, shared by online environments and offline SFT."""

import os, re, hashlib, json
from pathlib import Path

DEFAULT_SEED = 42
SEP = " [SEP] "
PAGE = re.compile(r"^Page (\d+) \(Total results: (\d+)\)$")
ASIN = re.compile(r"[A-Z0-9]{10}")
RANK = re.compile(
    r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)(?= (?:option|product|item|t-shirt)\b)",
    re.I,
)
WORDS = "first second third fourth fifth sixth seventh eighth ninth tenth".split()


def settings():
    mode = os.getenv("WEBSHOP_SEARCH_ORDER", "shuffled")
    if mode not in ("original", "shuffled"):
        raise ValueError(mode)
    return dict(
        mode=mode,
        seed=int(os.getenv("WEBSHOP_SEARCH_SEED", "42")),
        epoch=int(os.getenv("WEBSHOP_SEARCH_EPOCH", "0")),
        version="page-sha256-v1",
    )


def folder():
    cfg = settings()
    return (
        Path(__file__).resolve().parent
        / "prepared"
        / ("search-v1-s%d-e%d" % (cfg["seed"], cfg["epoch"]))
    )


def prepared(env, split):
    d = Path(__file__).resolve().parent / "prepared"
    if env == "webshop" and settings()["mode"] == "shuffled":
        d = folder()
    return d / f"{env}_{split}.json"


def parse_page(text):
    if "Total results:" not in text:
        return None
    fields = text.split(SEP)
    idx = next((i for i, x in enumerate(fields) if PAGE.fullmatch(x)), None)
    if idx is None:
        return None
    j = idx + 1
    while j < len(fields) and fields[j] in ("< Prev", "Next >"):
        j += 1
    if j == len(fields) or not ASIN.fullmatch(fields[j]):
        return None
    blocks = [fields[k : k + 3] for k in range(j, len(fields), 3)]
    if not all(len(b) == 3 and ASIN.fullmatch(b[0]) for b in blocks):
        raise ValueError("Unknown WebShop result layout")
    assert len({b[0] for b in blocks}) == len(blocks)
    return fields[:j], blocks, int(PAGE.fullmatch(fields[idx])[1])


def shuffle_page(text, item_id, cfg=None):
    cfg = settings() if cfg is None else cfg
    if cfg["mode"] == "original":
        return text
    parts = parse_page(text)
    if not parts:
        return text
    prefix, blocks, page = parts
    key = json.dumps(
        [
            cfg["version"],
            cfg["seed"],
            cfg["epoch"],
            item_id,
            page,
            sorted(b[0] for b in blocks),
        ],
        separators=(",", ":"),
    ).encode()
    ordered = sorted(blocks, key=lambda b: hashlib.sha256(key + b[0].encode()).digest())
    return SEP.join(prefix + [x for b in ordered for x in b])


def transform(row):
    import copy

    result = copy.deepcopy(row)
    if settings()["mode"] == "original":
        return result
    ms = result["messages"]
    for i, msg in enumerate(ms):
        if msg["role"] != "user" or not parse_page(msg["content"]):
            continue
        msg["content"] = shuffle_page(msg["content"], row["item_id"])
        ids = [x[0] for x in parse_page(msg["content"])[1]]
        following = ms[i + 1]
        assert following["role"] == "assistant"
        text = following["content"]
        click = re.search(r"(?im)^click\[([a-z0-9]{10})\]", text)
        if click:
            rank = ids.index(click[1].upper())
            if "first item that has a price within my budget" in text:
                text = text.replace(
                    "the first item that has a price within my budget",
                    "an item that has a price within my budget",
                )
            else:
                text = RANK.sub(WORDS[rank], text)
            following["content"] = text
        elif RANK.search(text):
            raise ValueError(row["item_id"])
    return result
