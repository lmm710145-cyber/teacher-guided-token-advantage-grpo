from pathlib import Path as P
import json, tempfile, hashlib, sys, shutil

here = P(__file__).resolve().parent
root = here.parent


def read(p):
    return json.loads(p.read_text())


def put(p, x):
    p.write_text(json.dumps(x, indent=2) + "\n")


v = read(here / "verified.json")
plans = {
    "opd": "opd-20261214/webshop-1.7B",
    "opd-plus3": "opd-plus3-20261215/webshop-1.7B",
    "hybrid": "mixed8-20261216/hybrid-webshop-1.7B",
    "token64": "mixed8-20261216/token64-webshop-1.7B",
    "normalized": "norm-webshop-20261218/token64-normalized",
}
for job, proto in plans.items():
    out = here / job
    out.mkdir(exist_ok=True)
    if (out / "config.json").exists():
        continue
    c = read(root / proto / "config.json")
    assert c["env"] == "webshop" and c["size"] == "1.7B"
    c.update(
        parent_checkpoint=v["student"],
        teacher_checkpoint=v["teacher"],
        teacher_sft_step=96,
        student_sft_step=96,
        search_order=v["search_order"],
        model_hashes=v["model_hashes"],
        original_config=proto + "/config.json",
        scratch=tempfile.mkdtemp(
            prefix="agent-ws-distill-" + job + "-", dir="/dev/shm"
        ),
        checkpointing="Atomic optimizer and rollout policy in private tmpfs, metrics and best/final exports on disk; intermediate OPD stage exports may be on tmpfs.",
    )
    if job.startswith("opd"):
        c.update(
            method="opd",
            tasks_per_update=32,
            checkpoint_interval=1,
            group_size=1,
            expected_trajectories=c["train_tasks"] * c["train_passes"],
        )
    if job == "opd-plus3":
        c.update(
            parent_checkpoint=str(here / "opd/final"),
            baseline_evaluation_path=str(here / "opd/final/evaluation.json"),
        )
    put(out / "config.json", c)
put(
    here / "plan.json",
    dict(
        jobs=["opd", "opd-plus3", "hybrid", "token64"],
        student=v["student"],
        teacher=v["teacher"],
        search_order=v["search_order"],
    ),
)
