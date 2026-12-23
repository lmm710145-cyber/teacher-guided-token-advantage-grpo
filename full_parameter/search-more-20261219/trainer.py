import os as _os, sys as _sys

"""WebShop shuffled SFT continuation and fresh teacher, in separate processes."""
import sys, os, json, math, time, random, shutil, tempfile, gc, subprocess
from pathlib import Path as P

here = P(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from common import (
    ROOT,
    DATA,
    MODELS,
    tokenizer,
    load_model,
    optimizer,
    collate,
    loss_sum,
    event,
    dump,
    sha,
)
import webshop_search as ws
from evaluate import offline
import torch
from transformers import AutoModelForCausalLM


def read(p):
    return json.loads(p.read_text())


def link(path, target):
    tmp = path.with_name(path.name + ".link")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target, target_is_directory=True)
    tmp.replace(path)


def scratch(out, label, parent):
    pointer = out / label
    if not pointer.is_symlink():
        link(
            pointer,
            tempfile.mkdtemp(dir=parent, prefix="agent-webshop-" + out.name + "-"),
        )
    p = pointer.resolve(strict=True)
    assert p.parent == P(parent) and p.stat().st_uid == os.getuid()
    return p


job = sys.argv[1]
assert job in ("student", "teacher")
student = job == "student"
size = "1.7B" if student else "4B"
out = here / job
prev = ROOT / "search-random-20261219/student"
source = prev / "checkpoint-step-32" if student else MODELS / "Qwen3-4B"
start = 32 if student else 0
stride = 8 if student else 32
total = 96 - start
warm = math.ceil(total * 0.1)
cuts = [0, 247, 495, 743, 991] if student else [0, 495, 991]
cfg = read((prev if student else ROOT / "runs/webshop-Qwen3-4B") / "config.json")
micro = cfg["micro"]
assert micro == (24 if student else 16) and cfg["effective_batch"] == 32
assert cfg["online_dev_selection_sha256"] == sha(DATA / "webshop/rl_dev.jsonl")
assert ws.settings() == dict(
    mode="shuffled", seed=42, epoch=0, version="page-sha256-v1"
)
assert (
    sha(ws.prepared("webshop", "dev"))
    == read(ws.folder() / "audit.json")["dev"]["prepared_sha"]
)
inputs = {}
for ep in range(start // 32, 3):
    d = ws.folder().parent / f"search-v1-s42-e{ep}"
    audit = read(d / "audit.json")
    p = d / "webshop_train.json"
    assert audit["search_order"] == dict(ws.settings(), epoch=ep)
    assert audit["train"]["n"] == 991 and audit["train"]["prepared_sha"] == sha(p)
    assert audit["train"]["raw_sha"] == cfg["source_sha256"]
    inputs[str(ep + 1)] = dict(
        path=str(p), search_order=audit["search_order"], **audit["train"]
    )
for key in ["prepared_sha256", "shuffled_source_sha256"]:
    cfg.pop(key, None)
cfg.update(
    version="webshop-shuffle-3epoch-v1",
    source=str(source),
    initial_step=start,
    epochs=total // 32,
    cumulative_epochs=3,
    total_steps=96,
    schedule_steps=total,
    warmup_steps=warm,
    optimizer_start="fresh",
    evaluation_epochs=[s / 32 for s in range(start + stride, 97, stride)],
    search_order=ws.settings(),
    train_by_epoch=inputs,
    train_max_length=max(x["max_length"] for x in inputs.values()),
    checkpoint_retention="persistent best and all metrics, tmpfs exports and rolling optimizer",
)
if (out / "config.json").exists():
    assert cfg == read(out / "config.json")
dump(out / "config.json", cfg)
weights = scratch(out, "exports", "/tmp")
state = scratch(out, "states", "/dev/shm") / "state.pt"
if student and not (out / "best_metrics.json").exists():
    init = read(source / "evaluation.json")
    assert init["step"] == 32 and init["online"]["search_order"] == ws.settings()
    assert init["online"]["task_source_sha256"] == cfg["online_dev_selection_sha256"]
    link(out / "best", source)
    dump(out / "best_metrics.json", init)


def status(phase, **kw):
    dump(
        out / "status.json",
        dict(state=phase, step=step, total_steps=96, updated=time.time(), **kw),
    )


def name(s):
    return f"checkpoint-step-{s}" if student else f"checkpoint-epoch-{s // 32}"


def score(m):
    return m["online"]["success_rate"], -m["offline"]["nll"]


def promote(m, ck):
    prior = (
        read(out / "best_metrics.json")
        if (out / "best_metrics.json").exists()
        else None
    )
    if prior and score(prior) >= score(m):
        return
    store = out / "retained"
    store.mkdir(exist_ok=True)
    dst = store / ck.name
    if not dst.exists():
        stage = store / (ck.name + ".writing")
        if stage.exists():
            shutil.rmtree(stage)
        required = sum(p.stat().st_size for p in ck.iterdir() if p.is_file())
        while shutil.disk_usage(out).free < required + 4.25 * 2**30:
            status("waiting_for_disk", required_bytes=required)
            time.sleep(30)
        shutil.copytree(ck, stage)
        for p in ck.iterdir():
            if p.is_file():
                assert p.stat().st_size == (stage / p.name).stat().st_size
        stage.rename(dst)
    assert read(dst / "evaluation.json") == m
    link(out / ck.name, dst)
    link(out / "best", dst)
    dump(out / "best_metrics.json", m)
    if prior and prior["step"] > start:
        old = store / name(prior["step"])
        temp = weights / old.name
        if old.exists() and (temp / "evaluation.json").exists():
            link(out / old.name, temp)
            shutil.rmtree(old)


def save():
    status("saving")
    opt.zero_grad()
    ck = weights / name(step)
    temp = weights / (ck.name + ".writing")
    if temp.exists():
        shutil.rmtree(temp)
    model.save_pretrained(temp, safe_serialization=True, max_shard_size="4GB")
    tok.save_pretrained(temp)
    dump(temp / "run_config.json", cfg)
    dump(temp / "milestone.json", dict(step=step, epoch=step / 32, actual_epoch=actual))
    if ck.exists():
        ck.rename(weights / (ck.name + f".interrupted-{time.time_ns()}"))
    temp.rename(ck)
    link(out / ck.name, ck)
    link(out / "latest", ck.name)
    partial = state.with_suffix(".writing")
    partial.unlink(missing_ok=True)
    if not student:
        state.unlink(missing_ok=True)
    torch.save(
        dict(
            step=step,
            config=cfg,
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all(),
        ),
        partial,
    )
    partial.replace(state)


def evaluate():
    ck = weights / name(step)
    dest = out / f"dev-step-{step}"
    if (ck / "evaluation.json").exists():
        m = read(ck / "evaluation.json")
    else:
        model.eval()
        opt.zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
        status("offline_evaluation")
        off = offline(model, tok, "webshop", micro)
        assert off["trajectories"] == 391
        ids = [id(p) for p in model.parameters()]
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        assert ids == [id(p) for p in model.parameters()]
        status("online_evaluation")
        if not (dest / "summary.json").exists():
            if dest.exists():
                dest.rename(out / (dest.name + f"-interrupted-{time.time_ns()}"))
            with (out / f"eval-step-{step}.log").open("a") as log:
                subprocess.run(
                    [
                        _os.environ.get("VLLM_PYTHON", _sys.executable),
                        "-u",
                        str(ROOT / "evaluate_fast.py"),
                        "--checkpoint",
                        str(ck),
                        "--size",
                        size,
                        "--env",
                        "webshop",
                        "--out",
                        str(dest),
                        "--tasks-file",
                        str(DATA / "webshop/rl_dev.jsonl"),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "SFT_CPU_THREADS": "1",
                        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                    },
                )
        online = read(dest / "summary.json")
        assert (
            online["complete"]
            and online["tasks"] == 413
            and online["greedy"]
            and online["search_pages"] > 0
        )
        assert (
            online["search_order"] == ws.settings()
            and online["task_source_sha256"] == cfg["online_dev_selection_sha256"]
        )
        m = dict(
            step=step,
            epoch=step / 32,
            actual_epoch=read(ck / "milestone.json")["actual_epoch"],
            offline=off,
            online=online,
        )
        dump(ck / "evaluation.json", m)
        event(out / "metrics.jsonl", m)
        if step < 96:
            model.cuda()
            assert ids == [id(p) for p in model.parameters()]
    dump(out / f"metrics-step-{step}.json", m)
    promote(m, ck)


began = time.monotonic()
step = start
try:
    status("loading")
    torch.manual_seed(42)
    tok = tokenizer(size)
    saved = (
        torch.load(state, map_location="cpu", weights_only=False, mmap=True)
        if state.exists()
        else None
    )
    if saved:
        assert saved["config"] == cfg
        step = saved["step"]
        source = weights / name(step)
    elif any(weights.glob("checkpoint-*")):
        raise RuntimeError("Check scratch state before resuming")
    if student or saved:
        model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model = load_model(size)
    assert all(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == cfg["total_parameters"]
    opt = optimizer(model)
    if saved:
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda"])
        del saved
        evaluate()
    for ep in range(start // 32, 3):
        if step >= (ep + 1) * 32:
            continue
        rows = read(P(inputs[str(ep + 1)]["path"]))
        assert len(rows) == 991
        order = list(range(991))
        random.Random(42 + ep).shuffle(order)
        for left, right in zip(cuts, cuts[1:]):
            if step >= 32 * ep + math.ceil(right / 32):
                continue
            ids = order[left:right]
            model.train()
            torch.cuda.reset_peak_memory_stats()
            status("training")
            for offset in range(0, len(ids), 32):
                selected = [rows[i] for i in ids[offset : offset + 32]]
                tokens = sum(r["target_tokens"] for r in selected)
                opt.zero_grad()
                lossval = 0.0
                t = time.monotonic()
                step += 1
                k = step - start
                factor = (
                    k / warm
                    if k <= warm
                    else 0.1
                    + 0.45 * (1 + math.cos(math.pi * (k - warm) / (total - warm)))
                )
                for group in opt.param_groups:
                    group["lr"] = cfg["lr"] * factor
                for pos in range(0, len(selected), micro):
                    batch = collate(selected[pos : pos + micro], tok)
                    loss = loss_sum(model, batch) / tokens
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite loss")
                    loss.backward()
                    lossval += loss.item()
                    opt.accumulate_grad()
                    del batch, loss
                norm = opt.clip_grad_norm_(1.0)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite gradient")
                opt.step()
                torch.cuda.synchronize()
                actual = ep + (left + min(offset + 32, len(ids))) / 991
                event(
                    out / "train.jsonl",
                    dict(
                        step=step,
                        total_steps=96,
                        epoch=actual,
                        loss=lossval,
                        grad_norm=float(norm),
                        lr=opt.param_groups[0]["lr"],
                        trajectories=len(selected),
                        target_tokens=tokens,
                        seconds=time.monotonic() - t,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    ),
                )
                status("training")
            if step % stride == 0:
                save()
                evaluate()
    assert step == 96 and all(
        (out / f"metrics-step-{s}.json").exists()
        for s in range(start + stride, 97, stride)
    )
    dump(
        out / "finished.json",
        dict(
            steps=step,
            new_steps=total,
            seconds=time.monotonic() - began,
            best_step=read(out / "best_metrics.json")["step"],
        ),
    )
    status("finished")
    state.unlink(missing_ok=True)
except BaseException as exc:
    status("failed", error=repr(exc))
    raise
