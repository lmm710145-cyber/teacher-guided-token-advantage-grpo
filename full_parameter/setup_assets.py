import json, pathlib, shutil, zipfile

ROOT = pathlib.Path(__file__).resolve().parent
alf = ROOT / "assets/alfworld"
with zipfile.ZipFile(alf / "json.zip") as z:
    z.extractall(alf)
from alfworld.info import ALFRED_PDDL_PATH, ALFRED_TWL2_PATH

(alf / "logic").mkdir(exist_ok=True)
shutil.copy(ALFRED_PDDL_PATH, alf / "logic/alfred.pddl")
shutil.copy(ALFRED_TWL2_PATH, alf / "logic/alfred.twl2")
data = ROOT.parent / "autodl-export-20261207/resplit-80-10-10-sft30-rl70-seed42"
for split in ["sft_train", "sft_dev", "rl_dev"]:
    tasks = [json.loads(l) for l in (data / "alfworld" / f"{split}.jsonl").open()]
    for task in tasks:
        task = task.get("metadata", task)
        p = alf / "json_2.1.1" / task["game_file"].split("/json_2.1.1/")[1]
        assert p.exists(), p
        assert (p.parent / "traj_data.json").exists(), p
print("ALFWorld assets validated", flush=True)
