import csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
OLD = ROOT.parent / "autodl-export-20261207/restored/qwen3-agent-benchmarks"
rows = []


def load(p):
    return json.loads(p.read_text())


def add(**v):
    rows.append(v)


for d in sorted((ROOT / "runs").iterdir()):
    if not d.is_dir():
        continue
    env, size = d.name.split("-Qwen3-")
    for p in sorted(d.glob("metrics-epoch-*.json")):
        m = load(p)
        o = m["online"]
        f = m["offline"]
        add(
            series="current_full_parameter",
            benchmark=env,
            model=size,
            split="dev",
            update=m["step"],
            epoch=m["epoch"],
            tasks=o["tasks"],
            successes=o["successes"],
            success_rate=o["success_rate"],
            nll=f["nll"],
            ppl=f["perplexity"],
            mean_reward=o["mean_reward"],
            mean_turns=o["mean_steps"],
            tokens_per_episode=o["mean_generated_tokens"],
            seconds=o["seconds"],
            context_limit_failures=o["context_limit_failures"],
            generation_limit_turns=o["generation_limit_turns"],
            scope="full"
            if o["tasks"] == (135 if env == "alfworld" else 413)
            else "subset100",
            source=str(p),
        )
# The stopped half-epoch had offline results but no completed formal online result.
p = ROOT / "runs/alfworld-Qwen3-4B/offline-epoch-0.5.json"
f = load(p)
add(
    series="current_full_parameter",
    benchmark="alfworld",
    model="4B",
    split="dev",
    update=6,
    epoch=0.5,
    nll=f["nll"],
    ppl=f["perplexity"],
    scope="offline_only_interrupted_online",
    source=str(p),
)
for env in ["alfworld", "webshop"]:
    # Token NLL uses token weights, rather than the different trajectory-mean metric.
    p = OLD / "reports/checkpoint_comparison/all_checkpoint_metrics.csv"
    base = {
        int(x["step"]): x
        for x in csv.DictReader(p.open(encoding="utf-8-sig"))
        if x["benchmark"] == env
    }
    q = OLD / f"reports/sft_epoch3/{env}/dev_metrics.csv"
    for x in csv.DictReader(q.open(encoding="utf-8-sig")):
        step = int(x["step"])
        sr = x.get("online_success_rate")
        b = base.get(step, {})
        nll = x.get("dev_token_nll") or b.get("dev_token_nll")
        if not nll and x.get("dev_token_perplexity"):
            nll = math.log(float(x["dev_token_perplexity"]))
        tasks = (
            int(
                x.get("online_tasks")
                or b.get("online_tasks")
                or (244 if env == "alfworld" else 393)
            )
            if sr
            else None
        )
        add(
            series="historical_lora",
            benchmark=env,
            model="4B",
            split="dev",
            update=step,
            epoch=float(x["actual_epoch"]),
            tasks=tasks,
            successes=int(
                x.get("online_successes")
                or b.get("online_successes")
                or round(float(sr) * tasks)
            )
            if sr
            else None,
            success_rate=float(sr) if sr else None,
            nll=float(nll),
            ppl=float(x["dev_token_perplexity"]),
            mean_reward=float(x["online_mean_reward"])
            if x.get("online_mean_reward")
            else None,
            mean_turns=float(x["online_mean_turns"])
            if x.get("online_mean_turns")
            else None,
            scope="historical_full" if sr else "offline_only",
            source=str(q),
            nll_source=str(p)
            if not x.get("dev_token_nll") and b.get("dev_token_nll")
            else str(q),
        )
    for p in sorted(
        (OLD / f"runs/student17_sft_v1/{env}").glob("eval-step-*/online.json")
    ):
        o = load(p)
        f = load(p.parent / "offline.json")
        add(
            series="historical_lora",
            benchmark=env,
            model="1.7B",
            split="dev",
            update=o["step"],
            epoch=o["epoch"],
            tasks=o["tasks"],
            successes=o["successes"],
            success_rate=o["success_rate"],
            nll=f["dev_token_nll"],
            ppl=f["dev_token_perplexity"],
            mean_reward=o["mean_reward"],
            mean_turns=o["mean_turns"],
            seconds=o["elapsed_seconds"],
            scope="historical_full",
            source=str(p),
            nll_source=str(p.parent / "offline.json"),
        )
for p in sorted(
    (ROOT / "runs-legacy-bf16/alfworld-Qwen3-4B").glob("metrics-epoch-*.json")
):
    m = load(p)
    o = m["online"]
    f = m["offline"]
    add(
        series="local_legacy_bf16",
        benchmark="alfworld",
        model="4B",
        split="dev",
        update=m["step"],
        epoch=m["epoch"],
        tasks=o["tasks"],
        successes=o["successes"],
        success_rate=o["success_rate"],
        nll=f["nll"],
        ppl=f["perplexity"],
        mean_turns=o["mean_steps"],
        seconds=o["seconds"],
        context_limit_failures=o["context_limit_failures"],
        scope="full_legacy_protocol",
        source=str(p),
    )
for p in sorted(
    (OLD / "runs/webshop_sft20_v1/webshop").glob("dev-step-*/summary.json")
):
    o = load(p)
    add(
        series="historical_1.7b_sft20_separate_schedule",
        benchmark="webshop",
        model="1.7B",
        split="dev",
        update=o["step"],
        tasks=o["tasks"],
        successes=o["successes"],
        success_rate=o["success_rate"],
        mean_reward=o["mean_first_reward"],
        seconds=o["seconds"],
        context_limit_failures=o["context_limit_failures"],
        scope="separate_20_update_lora_run_context4096",
        source=str(p),
    )
# Previous pass@5 and sampled test results are stored separately; no greedy mixing.
supp = []
for env in ["alfworld", "webshop"]:
    p = OLD / f"reports/sft_epoch3/{env}/pass5_metrics.csv"
    for x in csv.DictReader(p.open(encoding="utf-8-sig")):
        supp.append(
            {
                "benchmark": env,
                "model": "4B",
                "scope": "historical_dev_sampled_pass5",
                "source": str(p),
                **x,
            }
        )
p = OLD / "reports/test_selected_sft_grpo/metrics.csv"
for x in csv.DictReader(p.open(encoding="utf-8-sig")):
    if x["stage"] == "sft" and x["benchmark"] in ["alfworld", "webshop"]:
        supp.append(
            {
                "scope": "historical_test_sampled_pass1",
                "model": "4B",
                "source": str(p),
                **x,
            }
        )
(OUT / "supplementary_passk_test.json").write_text(
    json.dumps(supp, ensure_ascii=False, indent=2) + "\n"
)
rows.sort(
    key=lambda x: (x["series"], x["benchmark"], x["model"], x["update"], x["scope"])
)
fields = list(dict.fromkeys(k for r in rows for k in r))
with (OUT / "all_evaluations.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
(OUT / "all_evaluations.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
)
# Same-update, same-task local diagnostic comparison.
a = load(ROOT / "runs-legacy-bf16/alfworld-Qwen3-4B/dev-epoch-1.0/task_results.json")
b = load(ROOT / "runs/alfworld-Qwen3-4B/dev-epoch-1.0/task_results.json")
ids = {x["item_id"] for x in b}
a = [x for x in a if x["item_id"] in ids]
assert len(a) == len(b) == 100
(OUT / "same_update_same_tasks.json").write_text(
    json.dumps(
        {
            "update": 12,
            "benchmark": "alfworld",
            "model": "4B",
            "tasks": 100,
            "legacy_successes": sum(x["success"] for x in a),
            "current_successes": sum(x["success"] for x in b),
            "note": "Both optimizer implementation and evaluation backend/action handling changed; not a single-factor ablation.",
        },
        indent=2,
    )
    + "\n"
)
# All small-sample online debugging summaries are separated from formal evaluation.
diag = []
for p in (ROOT / "diagnostics-20261208").glob("*/summary.json"):
    d = load(p)
    if "successes" in d and "tasks" in d:
        diag.append({"source": str(p), "diagnostic_only": True, **d})
(OUT / "diagnostic_evaluations.json").write_text(
    json.dumps(diag, ensure_ascii=False, indent=2) + "\n"
)
# Explicit nearby-update pairs. No interpolation; updates remain visible.
pairs = []
for env, new, old4, old17 in [
    ("alfworld", 36, 33, 33),
    ("webshop", 32, 28, 28),
    ("webshop", 96, 84, 111),
]:
    for model, old_step in [("4B", old4), ("1.7B", old17)]:
        c = next(
            x
            for x in rows
            if x["series"] == "current_full_parameter"
            and x["benchmark"] == env
            and x["model"] == model
            and x["update"] == new
            and x["scope"] == "full"
        )
        h = next(
            x
            for x in rows
            if x["series"] == "historical_lora"
            and x["benchmark"] == env
            and x["model"] == model
            and x["update"] == old_step
        )
        pairs.append(
            {
                "benchmark": env,
                "model": model,
                "current_update": new,
                "current_success_rate": c["success_rate"],
                "previous_update": old_step,
                "previous_success_rate": h["success_rate"],
                "difference_percentage_points": 100
                * (c["success_rate"] - h["success_rate"]),
                "comparison": "Different dev sets and training/evaluation protocols; descriptive only",
            }
        )
(OUT / "nearby_update_comparison.json").write_text(
    json.dumps(pairs, ensure_ascii=False, indent=2) + "\n"
)
print("Formal/current/historical rows:", len(rows))
print("Nearby-update comparison:", json.dumps(pairs, ensure_ascii=False))
