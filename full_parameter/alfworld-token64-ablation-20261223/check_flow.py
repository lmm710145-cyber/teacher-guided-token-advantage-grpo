from pathlib import Path as P
from types import SimpleNamespace
from unittest.mock import patch
import sys, tempfile, json, torch
import train

d = P(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


order = read(d / "task-order.json")
cfg = read(d / "token100-grpo000/config.json")


class Model:
    def __init__(self, training):
        self.training = training

    def parameters(self):
        return [SimpleNamespace(requires_grad=self.training)]

    def save_pretrained(self, path, **kw):
        path.mkdir(exist_ok=True)
        (path / "model.safetensors").write_bytes(bytes([number % 256]) * 32)


class Tok:
    def save_pretrained(self, p):
        pass


def simulate(cmd, **kw):
    global number
    dest = P(cmd[cmd.index("--out") + 1])
    dest.mkdir(exist_ok=True)
    assert P(cmd[2]).exists()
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
                tasks=135,
                task_source_sha256=cfg["dev_sha256"],
                greedy=True,
                success_rate=0.90 if number == 128 else 0.80,
                mean_reward=0.87,
            ),
        )


def fake_update(s, t, r, o, es, c, step, total):
    assert s.training and not r.training and not t.training
    return dict(trajectories=len(es), parameters_changed=True, step=step, tokens=10)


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
    path = local / "config.json"
    cfg["scratch"] = str(td / "scratch")
    train.dump(path, cfg)
    train.MIN_MODEL_BYTES = 32
    opt = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda x: None)
    with (
        patch.object(train, "sha", sha),
        patch.object(train, "tokenizer", lambda x: Tok()),
        patch.object(train, "load", lambda path, training: Model(training)),
        patch.object(train, "MasterAdamW8bit", lambda *args, **kw: opt),
        patch.object(train, "update", fake_update),
        patch.object(train, "subprocess", SimpleNamespace(run=simulate, STDOUT=-2)),
        patch.object(
            sys, "argv", ["train.py", "--config", str(path), "--max-updates", "8"]
        ),
    ):
        train.main()
        assert read(local / "status.json")["step"] == 8
        sys.argv = sys.argv[:-2]
        train.main()
    assert read(local / "budget.json")["trajectories"] == 6056
    assert (
        read(local / "best/evaluation.json")["step"] == 128
        and read(local / "final/evaluation.json")["step"] == 190
    )
    assert not (local / "runtime/training_state.pt").exists()
    print("mock flow PASS", read(local / "budget.json"))
