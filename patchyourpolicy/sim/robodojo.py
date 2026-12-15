"""RoboDojo adapter: implements the programs' Scene interface from privileged simulator state and wraps Skills for the
teacher repairs. Install RoboDojo (https://github.com/robodojo-benchmark/RoboDojo) and put it on PYTHONPATH.

Only the generic predicates are implemented here; task-specific flags (e.g. "on_cradle", "inside_rack", "hung", "threaded")
read the RoboDojo task checker of each task (task/RoboDojo/tasks/<task>.py). Register additional flags with `FLAGS`."""
from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

FLAGS: dict[str, Callable] = {}


def flag(name: str):
    def deco(fn):
        FLAGS[name] = fn
        return fn
    return deco


class RoboDojoScene:
    """Scene over a RoboDojo env. `tick(obs, score)` must be called once per control step."""

    def __init__(self, env, env_idx: int = 0, pose_every: int = 5, history: int = 2000):
        self.env, self.i, self.t, self.score = env, env_idx, 0, 0.0
        self._scores: deque = deque(maxlen=history)
        self._poses: dict[str, deque] = {}
        self.pose_every = pose_every
        self.obs = None

    # --- bookkeeping ------------------------------------------------------------------------------------------------
    def tick(self, obs, score: float):
        self.obs, self.score = obs, float(score)
        self._scores.append((self.t, self.score))
        if self.t % self.pose_every == 0:
            for lbl in self.labels():
                self._poses.setdefault(lbl, deque(maxlen=200)).append((self.t, self.pose(lbl)[0]))
        self.t += 1

    def labels(self):
        return list(self.env.scene_manager.layout_manager.get_labels(env_idx=self.i))

    def pose(self, label):
        lm = self.env.scene_manager.layout_manager
        inst = lm.get_instance_name(label=label, env_idx=self.i)
        p, q = lm.get_instance_pose(inst_name=inst, env_idx=self.i)
        return np.asarray(p, float).reshape(-1), np.asarray(q, float).reshape(-1)

    # --- generic predicates -----------------------------------------------------------------------------------------
    def dist_xy(self, a, b):
        return float(np.linalg.norm(self.pose(a)[0][:2] - self.pose(b)[0][:2]))

    def near(self, a, b, r=0.10):
        return self.dist_xy(a, b) < r

    def tilt(self, obj):
        q = self.pose(obj)[1]
        w, x, y, z = q / np.linalg.norm(q)
        up_z = 1 - 2 * (x * x + y * y)                     # z component of the object's local z axis
        return float(np.degrees(np.arccos(np.clip(up_z, -1, 1))))

    def no_score_rise(self, steps):
        if not self._scores or self._scores[-1][0] < steps:
            return False
        recent = [s for t, s in self._scores if t >= self.t - steps]
        return max(recent) <= recent[0] + 1e-6

    def still(self, obj, steps, tol=0.003):
        h = [p for t, p in self._poses.get(obj, []) if t >= self.t - steps]
        return len(h) >= 2 and max(np.linalg.norm(p - h[0]) for p in h) < tol

    def flag(self, name, obj=None):
        if name not in FLAGS:
            raise KeyError(f"task flag '{name}' not registered; implement it from the RoboDojo task checker")
        return bool(FLAGS[name](self, obj))

    def value(self, name, obj=None):
        return float(FLAGS[name](self, obj))

    # held / released / grippers / home depend on the robot state layout of the obs; implement for your obs format.
    def held(self, obj):
        return bool(FLAGS["held"](self, obj)) if "held" in FLAGS else False

    def released(self, obj):
        return not self.held(obj)

    def grippers_open(self):
        return bool(FLAGS["grippers_open"](self, None)) if "grippers_open" in FLAGS else True

    def at_home(self, steps=0):
        return bool(FLAGS["at_home"](self, steps)) if "at_home" in FLAGS else False

    def goal_ok(self, obj):
        return bool(FLAGS["goal_ok"](self, obj)) if "goal_ok" in FLAGS else False

    def objects(self, kind):
        fn = FLAGS.get("objects:" + kind)
        return list(fn(self, None)) if fn else [lbl for lbl in self.labels() if lbl.startswith(kind)]
