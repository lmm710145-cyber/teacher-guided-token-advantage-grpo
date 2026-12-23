import argparse, json, time
from common import ROOT, DATA, read, dump
from evaluate import Bridge, parse_action

p = argparse.ArgumentParser()
p.add_argument("--env", required=True)
p.add_argument("--count", type=int, default=3)
args = p.parse_args()
bridge = Bridge(ROOT / f"{args.env}-replay-worker.log")
results = []
try:
    for row in read(DATA / args.env / "sft_dev.jsonl")[: args.count]:
        initial = bridge.call(op="reset", env=args.env, slot=0, task=row["metadata"])
        expected = row["messages"][2]["content"]
        assert initial["observation"] == expected, (initial["observation"], expected)
        diffs = []
        r = {"reward": 0.0}
        steps = 0
        for index, msg in enumerate(row["messages"]):
            if msg["role"] == "assistant" and msg.get("loss"):
                action = parse_action(msg["content"])
                assert action, msg
                r = bridge.call(op="step", env=args.env, slot=0, action=action)
                steps += 1
                if (
                    index + 1 < len(row["messages"])
                    and row["messages"][index + 1]["role"] == "user"
                    and r["observation"] != row["messages"][index + 1]["content"]
                ):
                    diffs.append(index)
                if r["done"]:
                    break
        results.append(
            {
                "item_id": row["item_id"],
                "reward": r["reward"],
                "steps": steps,
                "observation_mismatch_turns": diffs,
            }
        )
        print(results[-1], flush=True)
finally:
    bridge.close()
dump(ROOT / f"{args.env}-replay-check.json", results)
assert all(r["reward"] >= 1 - 1e-8 for r in results), results
