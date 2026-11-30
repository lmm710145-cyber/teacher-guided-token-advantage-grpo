"""Persistent, CPU-only accounting for online training (not dev/preflight).

The ledger records completed phases exactly once. An interrupted phase with
unknown cost must not silently reset the budget on resume.
"""

import json
import math
import time
from pathlib import Path

LIMITS = {
    "max_sampled_trajectories": "sampled_trajectories",
    "max_generated_tokens": "generated_tokens",
    "max_teacher_tokens": "teacher_target_tokens",
    "max_training_seconds": "training_seconds",
}


def validate_limits(config):
    for key in LIMITS:
        value = config.get(key)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{key} must be null or positive and finite")
        if key != "max_training_seconds" and not isinstance(value, int):
            raise ValueError(f"{key} must be an integer")


def collection_usage(batch):
    """All candidate trajectories count, even those discarded by GRPO."""
    candidates = batch["candidate_episodes"]
    accepted = batch["episodes"]
    groups = batch["groups"]

    def tokens(episodes):
        return sum(e["generated_tokens"] for e in episodes)

    return dict(
        candidate_groups=len(groups),
        accepted_groups=sum(bool(g["accepted"]) for g in groups),
        rejected_groups=sum(not g["accepted"] for g in groups),
        # OPD singleton batches have no group-relative variance.
        zero_variance_groups=sum(
            len(g["rewards"]) > 1 and not g["nonconstant"] for g in groups
        ),
        singleton_groups=sum(len(g["rewards"]) == 1 for g in groups),
        sampled_trajectories=len(candidates),
        accepted_trajectories=len(accepted),
        generated_tokens=tokens(candidates),
        accepted_generated_tokens=tokens(accepted),
        discarded_generated_tokens=tokens(candidates) - tokens(accepted),
        sampling_seconds=batch["seconds"],
        training_seconds=batch["seconds"],
    )


def teacher_usage(features, method):
    """Target positions scored and unpadded causal inputs; not FLOP estimates."""
    if method == "grpo":
        return dict(teacher_target_tokens=0, teacher_input_tokens=0)
    return dict(
        teacher_target_tokens=sum(len(f["target_positions"]) for f in features),
        teacher_input_tokens=sum(len(f["input_ids"]) for f in features),
    )


class BudgetLedger:
    def __init__(self, path, config, identity):
        self.path = Path(path)
        validate_limits(config)
        self.limits = {key: config.get(key) for key in LIMITS}
        self.data = dict(
            schema_version=1,
            fingerprint=identity,
            limits=self.limits,
            events={},
            pending=None,
            stop_reason=None,
        )
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if (
                self.data["fingerprint"] != identity
                or self.data["limits"] != self.limits
            ):
                raise ValueError("Budget ledger identity changed; use a new run")

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.snapshot(), indent=2) + "\n")
        temporary.replace(self.path)

    def totals(self):
        total = {}
        for event in self.data["events"].values():
            for key, value in event["usage"].items():
                total[key] = total.get(key, 0) + value
        return total

    def snapshot(self):
        return dict(self.data, totals=self.totals())

    def ensure_resumable(self):
        if self.data["pending"]:
            raise ValueError(
                "Interrupted training phase has unknown cost: "
                + self.data["pending"]["event_id"]
                + "; inspect its artifacts before starting a new run"
            )

    def begin(self, event_id):
        self.ensure_resumable()
        if event_id in self.data["events"]:
            raise ValueError("Budget event already recorded: " + event_id)
        self.data["pending"] = dict(event_id=event_id, started_at=time.time())
        self.write()

    def finish(self, event_id, usage):
        if any(
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or not math.isfinite(v)
            or v < 0
            for v in usage.values()
        ):
            raise ValueError("Usage counters must be finite and nonnegative")
        event = dict(usage=usage)
        if event_id in self.data["events"]:
            if self.data["events"][event_id] != event:
                raise ValueError("Conflicting accounting for cached event: " + event_id)
            return  # Loading the same durable batch is not new computation.
        pending = self.data["pending"]
        if pending and pending["event_id"] != event_id:
            raise ValueError("Another budget event is pending")
        self.data["events"][event_id] = event
        self.data["pending"] = None
        self.write()

    def remaining(self):
        totals = self.totals()
        return {
            metric: max(0, self.limits[key] - totals.get(metric, 0))
            for key, metric in LIMITS.items()
            if self.limits[key] is not None
        }

    def exhausted(self, metrics=None):
        for metric, value in self.remaining().items():
            if value <= 0 and (metrics is None or metric in metrics):
                return metric
        return None

    def stop(self, reason):
        self.data["stop_reason"] = reason
        self.write()

    def recover(self, run):
        """Recover only phases whose complete result is already durable."""
        pending = self.data["pending"]
        if not pending:
            return
        event_id = pending["event_id"]
        stage, step = event_id.split(":")[:2]
        folder = Path(run) / "batches" / f"update-{step}"
        if stage == "collect" and (folder / "batch.json").exists():
            batch = json.loads((folder / "batch.json").read_text())
            if "complete" in batch:
                self.finish(event_id, collection_usage(batch))
        elif (
            stage == "update"
            and (Path(run) / "checkpoints" / f"step-{step}" / "complete.json").exists()
        ):
            stats = json.loads((folder / "update.json").read_text())
            self.finish(
                event_id,
                dict(
                    effective_updates=1,
                    update_seconds=stats["seconds"],
                    training_seconds=stats["seconds"],
                ),
            )
        self.ensure_resumable()
