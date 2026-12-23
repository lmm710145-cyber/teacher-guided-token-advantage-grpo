"""Deterministic task coverage and scheduling for a continuation from saved best weights."""

import math
import random


def ordered_tasks(tasks, seed, epoch=0):
    result = list(tasks)
    random.Random(seed + epoch).shuffle(result)
    return result


def task_at(tasks, seed, cursor):
    epoch, index = divmod(cursor, len(tasks))
    return ordered_tasks(tasks, seed, epoch)[index]


def continuation_lr(config, local_step, cursor):
    # A new optimizer/scheduler phase, not an exact optimizer-state resume.
    warmup = config["warmup_steps"]
    if local_step <= warmup:
        return config["learning_rate"] * local_step / warmup
    progress = min(
        1.0,
        max(
            0.0,
            (cursor - config["start_cursor"])
            / (config["train_tasks"] - config["start_cursor"]),
        ),
    )
    return config["learning_rate"] * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def next_boundary(start, cursor, total, interval):
    return min(total, start + ((cursor - start) // interval + 1) * interval)
