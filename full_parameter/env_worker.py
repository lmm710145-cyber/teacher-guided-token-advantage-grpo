import webshop_search as ws

"""CPU-only JSON-lines environment bridge; stdout reserved for RPC."""
import contextlib, json, os, random, sys, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ALFWORLD_DATA"] = str(ROOT / "assets/alfworld")
VENDOR = ROOT / "vendor/AgentGym-main"
slots = {}
server = None
task_ids = {}


def reset(kind, slot, task):
    global server
    if kind == "alfworld":
        import yaml
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv

        class Single(AlfredTWEnv):
            def __init__(self, config):
                self.config = config
                self.train_eval = "eval_out_of_distribution"
                self.goal_desc_human_anns_prob = 0.0
                self.random_seed = 42
                self.game_files = []
                self.num_games = 0

        config = yaml.safe_load(
            (VENDOR / "agentenv-alfworld/configs/base_config.yaml").read_text()
        )
        game = (
            ROOT
            / "assets/alfworld/json_2.1.1"
            / task["game_file"].split("/json_2.1.1/")[1]
        )
        assert game.exists(), str(game)
        if slot in slots:
            slots[slot].close()
        base = Single(config)
        base.game_files = [str(game)]
        base.num_games = 1
        env = base.init_env(batch_size=1)
        obs, info = env.reset()
        slots[slot] = env
        ob = "\n".join(obs[0].split("\n\n")[1:])
        return {
            "observation": ob
            + "\nAVAILABLE ACTIONS: "
            + ",".join(info["admissible_commands"][0]),
            "reward": 0.0,
            "done": False,
        }
    sys.path.insert(0, str(VENDOR / "agentenv-webshop/webshop"))
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    if server is None:
        random.seed(233)
        first = WebAgentTextEnv(
            observation_mode="text", num_products=1000, human_goals=False
        )
        server = first.server
    index = task["environment_index"]
    task_ids[slot] = task.get("item_id", "webshop_" + str(index))
    assert index < len(server.goals)
    # Frozen task metadata is authoritative for this new split.
    server.goals[index] = {
        k: task[k]
        for k in (
            "asin",
            "category",
            "query",
            "name",
            "product_category",
            "instruction_text",
            "attributes",
            "price_upper",
            "goal_options",
            "weight",
        )
    }
    prefix = (
        f"grpo-slot-{slot}-" if os.environ.get("GRPO_ISOLATE_SESSIONS") == "1" else None
    )
    session_key = (prefix or "") + str(index)
    server.user_sessions.pop(session_key, None)
    env = WebAgentTextEnv(observation_mode="text", server=server, session_prefix=prefix)
    obs, _ = env.reset(session=index)
    slots[slot] = env
    assert (
        server.user_sessions[env.session]["goal"]["instruction_text"]
        == task["instruction_text"]
    )
    assert task["instruction_text"] in obs
    return {"observation": obs, "reward": 0.0, "done": False}


def step(kind, slot, action):
    env = slots[slot]
    if kind == "alfworld":
        ob, r, d, info = env.step([action])
        ob = ob[0]
        if ob.startswith("You arrive at loc "):
            ob = ob[ob.find(". ") + 2 :]
        return {"observation": ob, "reward": float(info["won"][0]), "done": bool(d[0])}
    ob, r, d, _ = env.step(action)
    ob = ws.shuffle_page(ob, task_ids[slot])
    return {"observation": ob, "reward": float(r), "done": bool(d)}


for line in sys.stdin:
    try:
        req = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            if req["op"] == "reset":
                out = reset(req["env"], req["slot"], req["task"])
            elif req["op"] == "step":
                out = step(req["env"], req["slot"], req["action"])
            elif req["op"] == "close":
                for env in slots.values():
                    env.close()
                slots.clear()
                out = {"closed": True}
            else:
                raise ValueError(req)
        print(json.dumps({"ok": True, **out}), flush=True)
    except Exception:
        print(json.dumps({"ok": False, "error": traceback.format_exc()}), flush=True)
