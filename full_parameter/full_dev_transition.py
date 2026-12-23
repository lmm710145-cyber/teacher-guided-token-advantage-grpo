import os as _os, sys as _sys

"""Reevaluate the retained best on full dev, then resume the training queue."""
import json, os, subprocess, time
from pathlib import Path
from common import ROOT, DATA, dump, event, sha

out = ROOT / "runs/alfworld-Qwen3-4B"
source = DATA / "alfworld/rl_dev.jsonl"
q = json.loads((ROOT / "queue-status.json").read_text())
q["pid"] = os.getpid()
q["jobs"][0].update(state="reevaluating_best_full_dev", pid=os.getpid())
dump(ROOT / "queue-status.json", q)
try:
    old = json.loads((out / "best_metrics.json").read_text())
    if old["online"].get("task_source_sha256") != sha(source):
        assert old["epoch"] == 2.0, (
            "Unexpected retained best; inspect before transition"
        )
        assert (
            json.loads((out / "best/evaluation.json").read_text())["epoch"]
            == old["epoch"]
        )
        destination = out / "dev-epoch-2.0-full"
        dump(
            ROOT / "full-dev-transition-status.json",
            {
                "state": "reevaluating_retained_best",
                "epoch": old["epoch"],
                "tasks": 135,
                "pid": os.getpid(),
            },
        )
        with (out / "eval-epoch-2.0-full.log").open("w") as log:
            subprocess.run(
                [
                    _os.environ.get("VLLM_PYTHON", _sys.executable),
                    "-u",
                    str(ROOT / "evaluate_fast.py"),
                    "--checkpoint",
                    str(out / "best"),
                    "--size",
                    "4B",
                    "--env",
                    "alfworld",
                    "--out",
                    str(destination),
                    "--tasks-file",
                    str(source),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    "SFT_CPU_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                },
            )
        online = json.loads((destination / "summary.json").read_text())
        assert (
            online["tasks"] == 135
            and online["complete"]
            and online["task_source_sha256"] == sha(source)
        )
        backup = out / "metrics-epoch-2.0-dev100.json"
        if not backup.exists():
            dump(backup, old)
        new = {
            **old,
            "online": online,
            "reevaluation": True,
            "reevaluation_reason": "User changed online dev from fixed 100 tasks to full dev",
            "reevaluated_at": time.time(),
        }
        dump(out / "metrics-epoch-2.0.json", new)
        dump(out / "best_metrics.json", new)
        dump(out / "best/evaluation.json", new)
        event(out / "metrics.jsonl", new)
    dump(
        ROOT / "full-dev-transition-status.json",
        {"state": "completed_resuming_queue", "pid": os.getpid(), "time": time.time()},
    )
    os.execv(
        _os.environ.get("TRAIN_PYTHON", _sys.executable),
        [
            _os.environ.get("TRAIN_PYTHON", _sys.executable),
            "-u",
            str(ROOT / "run_queue.py"),
        ],
    )
except BaseException as exc:
    dump(
        ROOT / "full-dev-transition-status.json",
        {"state": "failed", "error": repr(exc), "pid": os.getpid()},
    )
    raise
