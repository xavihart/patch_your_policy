"""Patched-policy controller (one episode).

  BASE --trigger g_k fires--> REINIT --> PATCH(P_k, mode prompt c_k) --done_k holds `done_hold` steps or budget--> REINIT --> BASE
Re-init: open the gripper (unless the mode carries the object), lift 5 cm, joint-space move to the episode's start joints, so the
patch always starts from a repeatable state and the base resumes from its own start state.
Release guard (optional): while the patch holds an object, block gripper-open commands unless `release_ok(scene)` holds; after
`guard_max` blocks the repair is ended (prevents learned time-based releases away from the target).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ControllerLog:
    segments: list = field(default_factory=list)      # (start, end, controller)
    events: list = field(default_factory=list)

    def seg(self, t0: int, t1: int, who: str) -> None:
        if t1 > t0:
            self.segments.append((t0, t1, who))


class PatchedPolicy:
    def __init__(self, base: Callable, patch: Callable, modes: list, reinit: Callable[[Any, bool], int],
                 max_triggers: int = 3, release_ok: Callable | None = None, guard_max: int = 3,
                 is_open_cmd: Callable[[Any], bool] | None = None):
        self.base, self.patch, self.modes, self.reinit = base, patch, modes, reinit
        self.max_triggers, self.release_ok, self.guard_max = max_triggers, release_ok, guard_max
        self.is_open_cmd = is_open_cmd or (lambda a: False)

    def run(self, env, max_steps: int) -> tuple[bool, ControllerLog]:
        log, t, seg0, fired = ControllerLog(), 0, 0, 0
        success = False
        while t < max_steps and not success:
            sc = env.scene()
            mode = next((m for m in self.modes if fired < self.max_triggers and m.trigger(sc)), None)
            if mode is None:
                _, success = env.step(self.base(env.observe()))
                t += 1
                continue
            fired += 1
            log.seg(seg0, t, "base"); log.events.append(dict(event="trigger", t=t, mode=mode.name))
            r = self.reinit(env, getattr(mode, "carry", False)); log.seg(t, t + r, "reinit"); t += r
            t0, held_ok, blocks = t, 0, 0
            while t < max_steps and t - t0 < mode.budget:
                a = self.patch(env.observe(), mode.prompt)
                if self.release_ok and self.is_open_cmd(a) and not self.release_ok(env.scene()):
                    blocks += 1
                    log.events.append(dict(event="release_blocked", t=t, mode=mode.name))
                    if blocks >= self.guard_max:
                        break
                    continue
                _, success = env.step(a)
                t += 1
                held_ok = held_ok + 1 if mode.done(env.scene()) else 0
                if held_ok >= mode.done_hold or success:
                    break
            log.seg(t0, t, "patch:" + mode.name)
            log.events.append(dict(event="patch_end", t=t, mode=mode.name, done=held_ok >= mode.done_hold, success=success))
            if success:
                break
            r = self.reinit(env, False); log.seg(t, t + r, "reinit"); t += r
            seg0 = t
        log.seg(seg0, t, "base")
        return success, log
