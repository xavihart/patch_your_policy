"""`robot`: the only tool the end-to-end agent gets (session directory from $PYP_E2E_SESSION).
  robot obs                                   current camera images + robot state (no motion)
  robot move --arm L|R [--dx M] [--dy M] [--dz M] [--droll RAD] [--dpitch RAD] [--dyaw RAD]
                                              relative end-effector motion in the world frame; clamped to 0.03 m / 0.2 rad per call
  robot gripper --arm L|R open|close|<0..1>   gripper opening (1 = fully open, 0 = closed)
  robot wait [--steps N]                      hold still for N simulation steps (default 20, max 60)
  robot done                                  declare the task finished and end the episode
Every motion command blocks until the simulator has executed it, then prints the new state and the image path."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .session import atomic_write, tile_view

MAX_M, MAX_RAD, MAX_WAIT = 0.03, 0.2, 60


def clamp(v: float, lim: float) -> float:
    return max(-lim, min(lim, v))


def build_command(op: str, arm: str | None = None, value: str | None = None, steps: int = 20, **d) -> dict:
    arm = {"L": "left", "R": "right"}.get(arm, arm)
    if op == "move":
        return dict(type="move", arm=arm, **{k: clamp(d.get(k, 0.0), MAX_M) for k in ("dx", "dy", "dz")},
                    **{k: clamp(d.get(k, 0.0), MAX_RAD) for k in ("droll", "dpitch", "dyaw")})
    if op == "gripper":
        v = {"open": 1.0, "close": 0.0}.get(value)
        if v is None:
            v = max(0.0, min(1.0, float(value)))
        return dict(type="gripper", arm=arm, value=v)
    if op == "wait":
        return dict(type="wait_steps", steps=max(1, min(MAX_WAIT, int(steps))))
    if op == "done":
        return dict(type="done")
    raise ValueError(op)


class Client:
    def __init__(self, session: Path):
        self.d = session

    def pending(self):
        try:
            return json.loads((self.d / "pending.json").read_text())
        except (OSError, ValueError):
            return None

    def wait_obs(self, after: int = -1, timeout: float = 900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            p = self.pending()
            if p and p["turn"] > after:
                return p
            time.sleep(0.3)
        return None

    def show(self, p: dict) -> None:
        st = json.loads((Path(p["dir"]) / "state.json").read_text())
        imgs = st.pop("images", {})
        print(json.dumps(st, indent=1))
        view = Path(p["dir"]) / "view.jpg"
        if not view.exists() and imgs:
            tile_view(imgs, view)
        print("image (head camera left, left-wrist top-right, right-wrist bottom-right; open it):")
        print(f"  view: {view}")
        if st.get("final"):
            print("EPISODE OVER. Stop now.")

    def send(self, cmd: dict) -> int:
        while True:
            p = self.wait_obs()
            if p is None:
                print("ERROR: simulator not responding")
                return 1
            if json.loads((Path(p["dir"]) / "state.json").read_text()).get("final"):
                self.show(p)
                return 0
            t = p["turn"]
            atomic_write(self.d / f"cmd_{t:03d}.json", json.dumps(cmd))
            while not (self.d / f"ack_{t:03d}").exists() and not (self.d / f"expired_{t:03d}").exists():
                time.sleep(0.2)
            if (self.d / f"ack_{t:03d}").exists():
                break
            (self.d / f"cmd_{t:03d}.json").unlink(missing_ok=True)   # turn expired: retry on the fresh observation
        nxt = self.wait_obs(after=t)
        if nxt is None:
            print("ERROR: no observation after command")
            return 1
        self.show(nxt)
        return 0


def main(argv=None) -> int:
    d = Path(os.environ.get("PYP_E2E_SESSION", ""))
    if not d.is_dir():
        print("ERROR: no session (set PYP_E2E_SESSION)")
        return 1
    ap = argparse.ArgumentParser(prog="robot")
    sub = ap.add_subparsers(dest="op", required=True)
    sub.add_parser("obs")
    m = sub.add_parser("move"); m.add_argument("--arm", required=True, choices=["L", "R"])
    for k in ("dx", "dy", "dz", "droll", "dpitch", "dyaw"):
        m.add_argument("--" + k, type=float, default=0.0)
    g = sub.add_parser("gripper"); g.add_argument("--arm", required=True, choices=["L", "R"]); g.add_argument("value")
    w = sub.add_parser("wait"); w.add_argument("--steps", type=int, default=20)
    sub.add_parser("done")
    a = ap.parse_args(argv)
    with (d / "tool_calls.jsonl").open("a") as fh:
        fh.write(json.dumps(dict(time=time.time(), argv=sys.argv[1:])) + "\n")
    c = Client(d)
    if a.op == "obs":
        p = c.wait_obs()
        if p is None:
            print("ERROR: simulator not responding")
            return 1
        c.show(p)
        return 0
    try:
        cmd = build_command(a.op, getattr(a, "arm", None), getattr(a, "value", None), getattr(a, "steps", 20),
                            **{k: getattr(a, k, 0.0) for k in ("dx", "dy", "dz", "droll", "dpitch", "dyaw")})
    except ValueError:
        print("ERROR: gripper value must be open, close or a number in [0, 1]")
        return 2
    return c.send(cmd)


if __name__ == "__main__":
    sys.exit(main())
