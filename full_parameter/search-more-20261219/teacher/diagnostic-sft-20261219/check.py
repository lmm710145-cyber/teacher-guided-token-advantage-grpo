if __name__ == "__main__":
    from pathlib import Path as P
    import sys, json, os, hashlib

    d = P(__file__).resolve().parent
    t = d.parent
    root = t.parents[1]
    sys.path.insert(0, str(root))
    os.chdir(root)

    def read(p):
        return json.loads(p.read_text())

    summary = read(t / "metrics-step-96.json")["online"]
    source = P(summary["task_source"])
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest() == summary["task_source_sha256"]
    )
    failed = {
        r["item_id"]
        for r in read(t / "dev-step-96/task_results.json")
        if not r["success"]
    }
    assert len(failed) == 39
    subset = d / "failed.jsonl"
    subset.write_text(
        "".join(
            row + "\n"
            for row in source.read_text().splitlines()
            if json.loads(row)["item_id"] in failed
        )
    )
    import evaluate_fast as ev
    import vllm

    real = vllm.LLM
    engine = None

    def load_once(**kw):
        global engine
        if engine is None:
            engine = real(**kw)
        return engine

    vllm.LLM = load_once
    pool = ev.EnvPool

    class Trace(pool):
        def __init__(self, out, count):
            self.out = out
            self.by_slot = {}
            super().__init__(out, count)

        def call_many(self, requests):
            results = super().call_many(requests)
            with (self.out / "actions.jsonl").open("a") as f:
                for r, result in zip(requests, results):
                    slot = r["slot"]
                    if r["op"] == "reset":
                        self.by_slot[slot] = r["task"]["item_id"]
                    else:
                        p = ev.ws.parse_page(result["observation"])
                        f.write(
                            json.dumps(
                                dict(
                                    item_id=self.by_slot[slot],
                                    action=r["action"],
                                    candidates=[v[0] for v in p[1]] if p else [],
                                )
                            )
                            + "\n"
                        )
            return results

    ev.EnvPool = Trace
    for seed, tasks in [(42, subset), (43, source)]:
        os.environ["WEBSHOP_SEARCH_SEED"] = str(seed)
        dest = d / f"s{seed}"
        sys.argv = [
            "evaluate_fast.py",
            "--checkpoint",
            str((t / "best").resolve()),
            "--size",
            "4B",
            "--env",
            "webshop",
            "--tasks-file",
            str(tasks),
            "--out",
            str(dest),
        ]
        ev.main()
        m = read(dest / "summary.json")
        assert m["complete"] and m["search_order"]["seed"] == seed
