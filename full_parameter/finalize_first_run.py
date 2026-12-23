# The first run was started before its tokenizer export template was installed.
# Apply the now-verified template to exports of that run; later runs load it directly.
import json, os, time
from pathlib import Path

r = Path(__file__).resolve().parent
run = r / "runs/alfworld-Qwen3-4B"
template = (r / "chat_template.jinja").read_text()
while True:
    for kind in ["latest", "best"]:
        p = run / kind / "chat_template.jinja"
        if p.exists() and p.read_text() != template:
            tmp = p.with_suffix(".jinja.tmp")
            tmp.write_text(template)
            tmp.replace(p)
    status = (
        json.loads((run / "status.json").read_text())
        if (run / "status.json").exists()
        else {}
    )
    if status.get("state") in ["finished", "failed"]:
        break
    time.sleep(10)
