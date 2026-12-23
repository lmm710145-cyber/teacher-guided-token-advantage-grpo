"""Paired WebShop dev comparisons, no optimizer actions."""

from pathlib import Path as P
import json, math

D = P(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def dump(p, v):
    tmp = p.with_suffix(".report-tmp")
    tmp.write_text(json.dumps(v, indent=2) + "\n")
    tmp.replace(p)


def results(p):
    x = read(p / "task_results.json")
    assert len(x) == 413 and len({v["item_id"] for v in x}) == 413
    return {v["item_id"]: int(v["success"]) for v in x}


new = D / "token64-normalized"
old = D.parent / "mixed8-20261216/token64-webshop-1.7B"
cases = {v["i"] for v in read(D / "probe_data/pivots.json")}


def compare(a, b):
    x, y = results(a), results(b)
    assert x.keys() == y.keys() and cases <= set(x)
    win = sum(x[i] > y[i] for i in x)
    loss = sum(x[i] < y[i] for i in x)
    n = win + loss
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(win, loss) + 1)) / 2**n)
    return dict(
        normalized=sum(x.values()),
        original=sum(y.values()),
        delta_pp=(win - loss) * 100 / len(x),
        gains=win,
        losses=loss,
        paired_exact_p_unadjusted=p,
        diagnostic34_normalized=sum(x[i] for i in cases),
        diagnostic34_original=sum(y[i] for i in cases),
    )


def write_report():
    res = {
        "pilot": compare(D / "pilot-dev-normalized", D / "pilot-dev-raw"),
        "same_step": [],
    }
    for file in sorted(
        new.glob("dev-tasks-*/evaluation.json"),
        key=lambda p: int(p.parent.name.split("-")[-1]),
    ):
        alt = old / file.parent.name
        row = read(file)
        b = read(alt / "evaluation.json")
        assert (
            row["step"] == b["step"]
            and row["online"]["task_source_sha256"] == b["online"]["task_source_sha256"]
        )
        res["same_step"].append(dict(step=row["step"], **compare(file.parent, alt)))
    if (new / "best_metrics.json").exists() and read(new / "best_metrics.json")[
        "step"
    ] > 0:
        best = read(new / "best_metrics.json")
        res["best_to_best"] = dict(
            step=best["step"],
            **compare(new / f"dev-tasks-{best['cursor']}", old / "dev-tasks-1408"),
        )
    dump(D / "comparison.json", res)
    return res


if __name__ == "__main__":
    print(write_report())
