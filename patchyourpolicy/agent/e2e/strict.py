"""Strict success check for end-to-end (and teacher) repairs: the target reached its goal, it was released, and the other
objects' goals are still satisfied. Only strict successes become training trajectories."""
from __future__ import annotations


def strict_success(target_ok: bool, released: bool, other_ok: bool, crashed: bool = False, retried: bool = False) -> bool:
    return bool(target_ok and released and other_ok and not crashed and not retried)


AGENT_TASK_PROMPT = """You control a bimanual robot in simulation through the `robot` command only (run `robot --help`).
One command per call; look at the returned image and state before the next command.
Goal: {goal}
Leave every other object where it is. When the goal is reached and the object is released, call `robot done`.
You have at most {budget} commands."""
