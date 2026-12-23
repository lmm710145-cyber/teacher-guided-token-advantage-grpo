"""CPU test of task boundaries, persistence and selection using mocked rollout/update and tiny weights."""

from pathlib import Path as P
from types import SimpleNamespace
from unittest.mock import patch
import sys, tempfile, os, json, torch, hashlib
import train, archive

base = P(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "mixed8-20261216"))
import core


def read(p):
    return json.loads(p.read_text())


order = read(base / "task-order.json")
cfg = read(base / "token100-grpo000/config.json")


class Model:
    def __init__(self, training):
        self.training = training

    def parameters(self):
        return [SimpleNamespace(requires_grad=self.training)]

    def save_pretrained(self, path, **kwargs):
        path.mkdir(exist_ok=True)
        (path / "model.safetensors").write_bytes(bytes([number % 256, 0]) * 4096)


class Tok:
    def save_pretrained(self, p):
        pass


def simulate(cmd, **kw):
    global number
    dest = P(cmd[cmd.index("--out") + 1])
    dest.mkdir(exist_ok=True)
    if "--cursor" in cmd:
        k = int(cmd[cmd.index("--cursor") + 1])
        number = int(cmd[cmd.index("--step") + 1])
        ids = order[k : k + 4]
        train.dump(
            dest / "episodes.json", [dict(item_id=i) for i in ids for _ in range(8)]
        )
        train.dump(
            dest / "summary.json",
            dict(cursor_start=k, cursor_end=k + len(ids), item_ids=ids),
        )
    else:
        train.dump(
            dest / "summary.json",
            dict(
                complete=True,
                tasks=413,
                task_source_sha256=cfg["dev_sha256"],
                search_order=cfg["search_order"],
                greedy=True,
                success_rate=0.90 if number == 416 else 0.80,
                mean_reward=0.87,
            ),
        )


def fake_update(s, t, r, o, es, c, step, total):
    assert s.training and not r.training and not t.training
    return dict(
        trajectories=len(es),
        parameters_changed=True,
        step=step,
        tokens=10,
        loss=0.5,
        reference_kl=0.01,
        local_rms=0.01,
        grad_norm_before_clip=0.1,
        behavior_error_mean=0.0,
    )


real_sha = train.sha


def sha(p):
    if str(p) in cfg["model_hashes"]:
        return cfg["model_hashes"][str(p)]
    return real_sha(p)


number = 0
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    td = P(tmp)
    local = td / "token100-grpo000"
    local.mkdir()
    fakebase = td / "base"
    fakebase.mkdir()
    (fakebase / "model.safetensors").write_bytes(bytes(8192))
    raw_encode = archive.encode

    def encode(start, policy, dest, step, h):
        raw_encode(fakebase, policy, dest, step, h)

    path = local / "config.json"
    cfg["scratch"] = tempfile.mkdtemp(dir="/dev/shm", prefix="agent-ws-distill-test-")
    train.dump(path, cfg)
    with (
        patch.object(train, "sha", sha),
        patch.object(train, "tokenizer", lambda x: Tok()),
        patch.object(core, "load", lambda path, training: Model(training)),
        patch.object(
            core,
            "MasterAdamW8bit",
            lambda *args, **kw: SimpleNamespace(state_dict=lambda: {}),
        ),
        patch.object(core, "update", fake_update),
        patch.object(train, "subprocess", SimpleNamespace(run=simulate, STDOUT=-2)),
        patch.object(archive, "encode", encode),
        patch.object(sys, "argv", ["train.py", "--config", str(path)]),
    ):
        train.main()
    assert read(local / "budget.json")["trajectories"] == 18488
    assert (
        read(local / "best/evaluation.json")["step"] == 416
        and read(local / "final/evaluation.json")["step"] == 578
    )
    assert len(list((local / "checkpoints").iterdir())) == 2
    print("mock flow PASS", read(local / "budget.json"))
