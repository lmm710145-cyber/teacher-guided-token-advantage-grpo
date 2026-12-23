import json, os, sys, subprocess
from pathlib import Path as P

sys.path.insert(0, str(P.cwd()))
import webshop_search as ws

data = P("../autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42/webshop")


def read(f):
    return [json.loads(x) for x in f.open()]


tasks = read(data / "sft_train_tasks.jsonl")
rows = read(ws.folder() / "sft_train.jsonl")
lookup = {x["item_id"]: x for x in tasks}


def test(mode, seed, slots):
    env = {
        **os.environ,
        "GRPO_ISOLATE_SESSIONS": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if mode:
        env.update(WEBSHOP_SEARCH_ORDER=mode)
    if seed:
        env.update(WEBSHOP_SEARCH_SEED=str(seed))
    proc = subprocess.Popen(
        ["env/bin/python", "-u", "env_worker.py"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )

    def call(**q):
        proc.stdin.write(json.dumps(dict(q, env="webshop")) + "\n")
        proc.stdin.flush()
        r = json.loads(proc.stdout.readline())
        assert r["ok"], r
        return r

    try:
        page = []
        for slot in range(slots):
            call(op="reset", slot=slot, task=lookup[rows[0]["item_id"]])
            page.append(
                call(
                    op="step",
                    slot=slot,
                    action=rows[0]["messages"][3]["content"]
                    .split("Action:")[-1]
                    .strip(),
                )["observation"]
            )
        assert len(set(page)) == 1
        for m in rows[0]["messages"][5::2]:
            v = call(
                op="step", slot=0, action=m["content"].split("Action:")[-1].strip()
            )
        print(
            mode, seed, slots, ws.parse_page(page[0])[1][0][0], v["reward"], v["done"]
        )
        return page[0], v["reward"]
    finally:
        proc.stdin.close()
        proc.wait()


original, r = test("original", None, 1)
shuffled, s = test(None, None, 8)
other, t = test(None, 43, 1)
assert r == s == t and original != shuffled != other
assert ws.shuffle_page(original, rows[0]["item_id"]) == shuffled
assert (
    ws.shuffle_page(original, rows[0]["item_id"], {**ws.settings(), "seed": 43})
    == other
)
assert ws.parse_page(shuffled)[1] == ws.parse_page(rows[0]["messages"][4]["content"])[1]
print("PASS")
