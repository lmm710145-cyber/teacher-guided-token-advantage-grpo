"""Fixed seed-42 stratified dev subset shared by models and epochs."""

import collections, json, math, random
from common import ROOT, DATA, read, dump, sha

out = ROOT / "evaluation-subsets"
out.mkdir(exist_ok=True)
for env, key in [("alfworld", "task_type"), ("webshop", "category")]:
    source = DATA / env / "rl_dev.jsonl"
    rows = read(source)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    n = 100
    exact = {k: n * len(v) / len(rows) for k, v in groups.items()}
    quotas = {k: math.floor(v) for k, v in exact.items()}
    for k in sorted(groups, key=lambda k: (-(exact[k] - quotas[k]), k))[
        : n - sum(quotas.values())
    ]:
        quotas[k] += 1
    rng = random.Random(42)
    selected = []
    for k in sorted(groups):
        pool = sorted(groups[k], key=lambda x: x["item_id"])
        rng.shuffle(pool)
        selected += pool[: quotas[k]]
    rng.shuffle(selected)
    assert len(selected) == 100 and len({r["item_id"] for r in selected}) == 100
    assert {r["item_id"] for r in selected} <= {r["item_id"] for r in rows}
    dest = out / f"{env}-dev100.jsonl"
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    dump(
        out / f"{env}-dev100-manifest.json",
        {
            "dataset": env,
            "seed": 42,
            "source": str(source),
            "source_sha256": sha(source),
            "source_tasks": len(rows),
            "selected_tasks": len(selected),
            "stratification_field": key,
            "source_category_counts": {k: len(v) for k, v in sorted(groups.items())},
            "selected_category_counts": quotas,
            "selection_sha256": sha(dest),
            "item_ids": [r["item_id"] for r in selected],
            "shared_across_models_and_epochs": True,
        },
    )
    print(env, quotas)
