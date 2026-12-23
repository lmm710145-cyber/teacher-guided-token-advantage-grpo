import json, sys, os, collections
from pathlib import Path as P

d = P(__file__).resolve().parent
sys.path.insert(0, str(P.cwd()))
sys.stdin = open(os.devnull)
import env_worker as env

g = {x["item_id"]: x for x in map(json.loads, open(d / "failed.jsonl"))}
a = collections.defaultdict(list)
for x in map(json.loads, open(d / "s42/actions.jsonl")):
    a[x["item_id"]].append(x)


def kind(k):
    return (
        "absent"
        if g[k]["asin"] not in a[k][0]["candidates"]
        else "wrong"
        if a[k][1]["action"].lower() != "click[" + g[k]["asin"].lower() + "]"
        else "same"
    )


res = []
for k, t in g.items():
    env.reset("webshop", 0, t)
    for x in a[k]:
        r = env.step("webshop", 0, x["action"])
    s = env.server.user_sessions[env.slots[0].session]
    info = s["verbose_info"]
    entry = dict(
        item=k,
        kind=kind(k),
        reward=s["reward"],
        options=s["options"],
        required=t["goal_options"],
        info=info,
    )
    if kind(k) == "same":
        print(entry)
    if kind(k) == "wrong":
        env.reset("webshop", 0, t)
        for act in (
            [a[k][0]["action"], "click[" + t["asin"] + "]"]
            + ["click[" + v + "]" for v in t["goal_options"].values()]
            + ["click[Buy Now]"]
        ):
            r = env.step("webshop", 0, act)
        entry["target_reward"] = r["reward"]
    res.append(entry)
print(
    "target success if chosen with goal options",
    sum(x.get("target_reward", 0) >= 1 - 1e-8 for x in res),
    "of 27",
)
print(
    "reward shortfalls",
    collections.Counter(
        k
        for x in res
        for k in ["r_type", "r_att", "r_option", "r_price"]
        if x["info"].get(k, 1) < 1
    ),
)
(d / "replay.json").write_text(json.dumps(res, indent=2))
