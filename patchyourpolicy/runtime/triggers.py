"""Causal trigger families used at test time and in offline replay (gate G0).

  E(d)  release / knock-off event: an object leaves its goal or is let go away from it and, d pose samples later, it is still
        not at its goal and not re-grasped -> fire.
  S(W)  stall: no task-score increase for W steps while the task is not complete.
  H(N)  done-not-home: all goals met with open grippers but the robot is not home N steps later.
A trigger set fires at the earliest of its members.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class Frame:
    t: int
    score: float
    complete: bool = False          # all goals met
    grippers_open: bool = False
    home: bool = False
    events: tuple = ()              # e.g. ("release:headset",) at the sample where the event happens
    at_goal: tuple = ()             # objects at their goal at this sample
    held: tuple = ()                # objects held at this sample


def fire_stall(frames: Sequence[Frame], W: int) -> int | None:
    best, t_best = -1e9, None
    for f in frames:
        if f.complete:
            return None
        if f.score > best + 1e-6:
            best, t_best = f.score, f.t
        elif t_best is not None and f.t - t_best >= W:
            return f.t
    return None


def fire_done_not_home(frames: Sequence[Frame], N: int) -> int | None:
    t0 = None
    for f in frames:
        if f.complete and f.grippers_open and not f.home:
            t0 = f.t if t0 is None else t0
            if f.t - t0 >= N:
                return f.t
        else:
            t0 = None
    return None


def fire_event(frames: Sequence[Frame], d: int) -> int | None:
    for i, f in enumerate(frames):
        for ev in f.events:
            kind, obj = ev.split(":", 1)
            if kind not in ("release", "knock", "fall"):
                continue
            j = i + d
            if j < len(frames) and obj not in frames[j].at_goal and obj not in frames[j].held:
                return frames[j].t
    return None


def fire_set(frames: Sequence[Frame], E: int | None = None, S: int | None = None, H: int | None = None) -> int | None:
    ts = [t for t in (fire_event(frames, E) if E is not None else None,
                      fire_stall(frames, S) if S is not None else None,
                      fire_done_not_home(frames, H) if H is not None else None) if t is not None]
    return min(ts) if ts else None


# trigger sets selected by offline replay on the OpenWAM-alpha base rollouts (seed-2 layouts)
TRIGGER_V2 = {"storage": dict(E=2, S=800), "stack": dict(E=1, S=320), "mug": dict(E=1, S=100), "insert": dict(E=1, S=128),
              "screws": dict(S=600, H=60)}
