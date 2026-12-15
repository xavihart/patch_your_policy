"""Gate G0: offline trigger replay on recorded base rollouts (no simulation).

Input: a JSON list of episodes {"success": bool, "budget": int, "frames": [Frame fields...]} (see runtime.triggers.Frame).
For a trigger set we report recall (fires on failed episodes before the budget), false-fire rate on successful episodes
(fires before the episode's natural end), and the median steps left at fire; the budget check compares steps left with
margin x (repair length + re-init).

    pyp-replay episodes.json --E 1 --S 320 --repair-len 73 --units 2
"""
from __future__ import annotations

import argparse
import json
import statistics

from ..runtime.triggers import Frame, fire_set


def replay(episodes: list[dict], E=None, S=None, H=None, repair_len: float = 0.0, units: int = 1, reinit: int = 24,
           margin: float = 1.3) -> dict:
    fails = [e for e in episodes if not e["success"]]
    succs = [e for e in episodes if e["success"]]
    need = margin * units * (repair_len + reinit)
    left, fired_f, ok_budget, ff = [], 0, 0, 0
    for e in fails:
        t = fire_set([Frame(**f) for f in e["frames"]], E, S, H)
        if t is not None and t < e["budget"]:
            fired_f += 1
            left.append(e["budget"] - t)
            ok_budget += (e["budget"] - t) >= need
    for e in succs:
        fr = [Frame(**f) for f in e["frames"]]
        t = fire_set(fr, E, S, H)
        ff += t is not None and t < fr[-1].t
    return dict(recall=fired_f / max(1, len(fails)), fired=fired_f, failures=len(fails), false_fire=ff / max(1, len(succs)),
                false_fires=ff, successes=len(succs), median_steps_left=statistics.median(left) if left else None,
                need=need, budget_ok=ok_budget / max(1, len(fails)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes"); ap.add_argument("--E", type=int); ap.add_argument("--S", type=int); ap.add_argument("--H", type=int)
    ap.add_argument("--repair-len", type=float, default=0.0); ap.add_argument("--units", type=int, default=1)
    a = ap.parse_args(argv)
    print(json.dumps(replay(json.load(open(a.episodes)), a.E, a.S, a.H, a.repair_len, a.units), indent=1))


if __name__ == "__main__":
    main()
