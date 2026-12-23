import json, sys, time
from pathlib import Path as P

d = P(__file__).resolve().parent
baseline = sys.argv[1] == "raw"
if baseline:
    sys.path.insert(0, str(d.parent / "mixed8-20261216"))
sys.path.insert(0, str(d.parent))
from core import update, load, MasterAdamW8bit, torch
from common import tokenizer

torch.manual_seed(42)
c = json.loads((d / "token64-normalized/config.json").read_text())
s = load(c["parent_checkpoint"], True)
t = load(c["teacher_checkpoint"], False)
r = load(c["parent_checkpoint"], False)
opt = MasterAdamW8bit(s, lr=c["learning_rate"])
es = json.loads((d / "pilot/episodes.json").read_text())
m = update(s, t, r, opt, es, c, 1, 578)
print(m, flush=True)
(d / f"pilot-{sys.argv[1]}.json").write_text(json.dumps(m, indent=2))
out = P("/tmp/agent-norm-webshop-1218-pilot") / sys.argv[1]
s.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
tokenizer("1.7B").save_pretrained(out)
