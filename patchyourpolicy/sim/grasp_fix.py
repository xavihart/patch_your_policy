"""Free-nut grasp fix for the fasten-screws teacher.

The stock top-down nut grasp aims ~3 mm too low: the fingers land on the nut and stall (gripper stays ~94% open). A sweep on
deterministic always-fail / always-succeed (layout, nut) pairs lifted 21/21 always-fail and 15/15 always-succeed nuts when the
grasp targets 3 mm higher. Pick attempts k = 0, 1, 2 use GRASP_FIX[k] instead of the stock -3 mm / +30 deg retries.
This roughly doubled the teacher's strict-repair yield (0.45 -> 0.95 strict units per episode)."""
from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from .skills import qmat, qmul, qz

GRASP_FIX = [dict(dz=0.003), dict(dz=0.006), dict(dz=0.003, perp=-0.004)]


@contextmanager
def nut_grasp_fix(sk):
    """Temporarily patch a Skills instance so free-nut picks use GRASP_FIX."""
    old_pick, old_cg = sk.pick, sk.choose_grasp
    st = dict(k=None)

    def pick_fixed(label, *a, **kw):
        st["k"] = 0
        try:
            return old_pick(label, *a, **kw)
        finally:
            st["k"] = None

    def cg_fixed(label, kind, arm, approach):
        a_, gpos, gq = old_cg(label, kind, arm, approach)
        if kind != "nut" or st["k"] is None:
            return a_, gpos, gq
        k = st["k"]; st["k"] += 1
        f = GRASP_FIX[min(k, len(GRASP_FIX) - 1)]
        gpos = np.asarray(gpos, float) + [0, 0, f["dz"] + 0.003 * k] + qmat(gq)[:, 0] * f.get("perp", 0.0)  # cancels pick's retry drop
        gq = qmul(qz(-math.pi / 6 * k), gq)  # cancels pick's +30 deg per retry
        return a_, gpos, gq

    sk.pick, sk.choose_grasp = pick_fixed, cg_fixed
    try:
        yield sk
    finally:
        sk.pick, sk.choose_grasp = old_pick, old_cg
