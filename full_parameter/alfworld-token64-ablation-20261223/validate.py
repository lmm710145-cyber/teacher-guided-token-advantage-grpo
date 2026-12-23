import sys, json, math, random
from pathlib import Path as P

d = P(__file__).resolve().parent
root = d.parent
sys.path[:0] = [str(root / "mixed8-20261216"), str(root)]
import torch
from core import combine, objective, make_features, teacher_support, student_baseline
from grpo_traversal import ordered_tasks
from common import DATA, read


def get(p):
    return json.loads(P(p).read_text())


plan = get(d / "plan.json")
base = get(plan["control"])
torch.manual_seed(42)
order = [
    i["item_id"] for i in ordered_tasks(read(DATA / "alfworld/rl_train.jsonl"), 42)
]
assert order == get(d / "task-order.json")
assert len(order) == 757 and len(set(order)) == 757
assert sum(len(order[k : k + 4]) * 8 for k in range(0, len(order), 4)) == 6056
for name, pair in zip(
    plan["jobs"], [(1.0, 0.0), (0.75, 0.25), (0.25, 0.75)], strict=True
):
    c = get(d / name / "config.json")
    assert {k for k in set(c) | set(base) if c.get(k) != base.get(k)} == {
        "token_weight",
        "grpo_weight",
        "objective",
        "scratch",
    }
    assert (c["token_weight"], c["grpo_weight"]) == pair
    assert (
        c["teacher_top_k"] == 64
        and not c["group_filter"]
        and c["kl_beta"] == 0.01
        and c["clip_epsilon"] == 0.2
    )
    z = torch.linspace(-2, 2, 100).repeat(2, 1)
    ids, p, r, hit = teacher_support(z, torch.tensor([0, 99]), 64)
    b = student_baseline(-z, ids, p)
    assert p.shape == (2, 64) and hit.tolist() == [False, True] and (p.sum(1) < 1).all()
    a = torch.tensor([-1.0, 1.0])
    adv = combine(a, r, b, c)
    torch.testing.assert_close(adv, pair[0] * (r - b) + pair[1] * a)
    lp = torch.tensor([-0.1, -0.4], requires_grad=True)
    old = lp.detach()
    ref = old - 0.17
    loss, *_ = objective(lp, old, ref, adv, torch.tensor([0.5, 0.5]), None, 2, c)
    loss.backward()
    torch.testing.assert_close(lp.grad, -0.5 * adv + 0.005 * (1 - (ref - old).exp()))
    if pair[1] == 0:
        torch.testing.assert_close(adv, combine(-a, r, b, c))
    es = [
        dict(
            item_id=str(i),
            attempt=j + 1,
            reward=1.0,
            trace=[dict(prompt_ids=[1], output_ids=[2], behavior_logprobs=[-0.3])],
        )
        for i in range(4)
        for j in range(8)
    ]
    fs, n = make_features(es, 8)
    assert n == 0 and len(fs) == 32
    print(
        name,
        "PASS",
        pair,
        "190 updates, 6056 trajectories, top64 and policy/regularization gradients checked",
    )
from common import sha
from evaluate import Bridge
from tempfile import TemporaryDirectory

for f, h in base["model_hashes"].items():
    assert sha(f) == h, f
for split, n in [("train", 757), ("dev", 135)]:
    f = DATA / "alfworld" / ("rl_" + split + ".jsonl")
    assert sha(f) == base[split + "_sha256"]
    tasks = read(f)
    assert len(tasks) == n
    for task in tasks:
        assert (
            root
            / "assets/alfworld/json_2.1.1"
            / task["game_file"].split("/json_2.1.1/")[1]
        ).is_file()
print("Verified all model hashes, 757 train and 135 dev games")
with TemporaryDirectory() as tmp:
    bridge = Bridge(P(tmp) / "bridge.log")
    try:
        first = ordered_tasks(read(DATA / "alfworld/rl_train.jsonl"), 42)[0]
        resp = bridge.call(op="reset", env="alfworld", slot=0, task=first)
        act = resp["observation"].split("AVAILABLE ACTIONS: ")[1].split(",")[0]
        assert "observation" in bridge.call(
            op="step", env="alfworld", slot=0, action=act
        )
        print("ALFWorld reset and action passed", first["item_id"])
    finally:
        bridge.close()
print("PASS")
