"""Serial experiment plans; execution delegates to the existing training CLI."""

import fcntl
import hashlib
import itertools
import json
import math
import subprocess
from pathlib import Path

from .config import ROOT, METHODS, load, fingerprint

SHARED = (
    "benchmark",
    "student_model",
    "parent_checkpoint",
    "train_data",
    "dev_data",
    "cutoff_length",
    "max_new_tokens",
    "max_turns",
    "sampling",
    "dev_sampling",
    "max_steps",
    "eval_steps",
    "max_sampled_trajectories",
    "max_generated_tokens",
    "max_teacher_tokens",
    "max_training_seconds",
)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def expand(spec):
    if set(spec) - {"configs", "seeds", "top_k", "token_lambda"}:
        raise ValueError("Unknown suite fields")
    seeds = spec["seeds"]
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Seeds must be unique nonnegative integers")
    configs = spec["configs"]
    if not configs or set(configs) - set(METHODS):
        raise ValueError("Unknown or empty method set")
    jobs, reference, teacher = [], None, None
    for method in METHODS:
        if method not in configs:
            continue
        path = ROOT / configs[method]
        cfg = load(path)
        if cfg["method"] != method:
            raise ValueError("Config method differs from suite key")
        shared = {key: cfg[key] for key in SHARED}
        if reference is not None and shared != reference:
            raise ValueError(
                "Shared starting model, data or evaluation/budget settings differ"
            )
        reference = shared
        if method != "grpo":
            identity = {
                key: cfg[key] for key in ("teacher_model", "teacher_checkpoint")
            }
            if teacher is not None and teacher != identity:
                raise ValueError("Teacher identity differs")
            teacher = identity
        ks = (
            spec.get("top_k", [cfg["teacher_top_k"]])
            if method == "tokenadv"
            else [cfg["teacher_top_k"]]
        )
        weights = (
            spec.get("token_lambda", [cfg["token_lambda"]])
            if method == "tokenadv"
            else [cfg["token_lambda"]]
        )
        if (
            not ks
            or any(type(k) is not int or not 1 <= k <= 151936 for k in ks)
            or len(set(ks)) != len(ks)
        ):
            raise ValueError("Invalid or duplicate top_k grid")
        if (
            not weights
            or any(
                type(w) not in (int, float) or not math.isfinite(w) or w < 0
                for w in weights
            )
            or len(set(weights)) != len(weights)
        ):
            raise ValueError("Invalid or duplicate token_lambda grid")
        for seed, k, weight in itertools.product(seeds, ks, weights):
            config = load(
                path, [f"seed={seed}", f"teacher_top_k={k}", f"token_lambda={weight}"]
            )
            key = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest()[:16]
            jobs.append(
                dict(
                    id=f"{method}-seed-{seed}-{key}",
                    config=config,
                    fingerprint=fingerprint(config),
                )
            )
    if "tokenadv" not in configs and ("top_k" in spec or "token_lambda" in spec):
        raise ValueError("K/lambda grid requires tokenadv")
    return dict(schema_version=1, shared=reference, jobs=jobs)


def execute(spec, output, *, dry_run=False, runner=subprocess.run):
    output = Path(output).resolve()
    # Generated configs must not change the training code/config fingerprint itself.
    if any(output.is_relative_to(ROOT / d) for d in ("configs", "scripts", "training")):
        raise ValueError("Suite output must be outside source/config directories")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = expand(spec)
        manifest = output / "suite.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError(
                "Suite code, assets or configuration changed; use a new output directory"
            )
        write(manifest, plan)
        for job in plan["jobs"]:
            path = output / "configs" / (job["id"] + ".json")
            if path.exists() and json.loads(path.read_text()) != job["config"]:
                raise ValueError("Generated configuration changed")
            write(path, job["config"])
        if dry_run:
            return plan
        for job in plan["jobs"]:
            cfg = job["config"]
            if fingerprint(cfg) != job["fingerprint"]:
                raise ValueError("Inputs changed during suite execution")
            run = output / "runs" / job["id"]
            status = output / "status" / (job["id"] + ".json")
            complete = run / "complete.json"
            if complete.exists():
                done = json.loads(complete.read_text())
                recorded = json.loads((run / "config.json").read_text())
                if (
                    done.get("complete") is not True
                    or done.get("steps") != cfg["max_steps"]
                    or recorded != cfg
                ):
                    raise ValueError("Invalid completion record: " + job["id"])
                write(status, dict(status="complete", id=job["id"]))
                continue
            command = [
                cfg["train_python"],
                str(ROOT / "scripts/train_rl.py"),
                "both",
                "--config",
                str(output / "configs" / (job["id"] + ".json")),
                "--run",
                str(run),
            ]
            write(status, dict(status="running", id=job["id"], command=command))
            log = output / "logs" / (job["id"] + ".log")
            log.parent.mkdir(exist_ok=True)
            try:
                with log.open("a") as stream:
                    process = runner(
                        command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
                    )
                if process.returncode:
                    raise RuntimeError(
                        f"Experiment {job['id']} exited {process.returncode}; see {log}"
                    )
                if not complete.exists():
                    raise RuntimeError(
                        f"Experiment {job['id']} did not complete (possibly budget exhausted); see {run}"
                    )
                done = json.loads(complete.read_text())
                if (
                    done.get("complete") is not True
                    or done.get("steps") != cfg["max_steps"]
                    or json.loads((run / "config.json").read_text()) != cfg
                ):
                    raise ValueError("Invalid completion record: " + job["id"])
                write(status, dict(status="complete", id=job["id"]))
            except BaseException as exc:
                write(
                    status,
                    dict(
                        status="interrupted"
                        if isinstance(exc, KeyboardInterrupt)
                        else "failed",
                        id=job["id"],
                        error=str(exc),
                    ),
                )
                raise
        return plan
