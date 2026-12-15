"""File-based session shared by the simulator (SessionBridge) and the agent's `robot` CLI.

Layout of a session directory:
  turn_NNN/state.json, turn_NNN/<cam>.png, turn_NNN/view.jpg   observation of turn NNN (written by the bridge)
  pending.json                                                  {"turn": N, "dir": ".../turn_NNN"}  (latest observation)
  cmd_NNN.json                                                  the agent's command for turn N (written by the CLI)
  ack_NNN / expired_NNN                                         bridge accepted the command / turn timed out
  tool_calls.jsonl                                              every CLI invocation (audit)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

CAMS_TILED = (("cam_head", (0, 0), (640, 480)), ("cam_left_wrist", (640, 0), (320, 240)), ("cam_right_wrist", (640, 240), (320, 240)))


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def tile_view(images: dict[str, str], out: Path) -> Path:
    """One JPEG per turn (head camera left, wrist cameras right): keeps request sizes within API limits."""
    from PIL import Image
    canvas = Image.new("RGB", (960, 480))
    for cam, xy, size in CAMS_TILED:
        if cam in images:
            canvas.paste(Image.open(images[cam]).convert("RGB").resize(size), xy)
    tmp = out.with_suffix(".tmp.jpg")
    canvas.save(tmp, "JPEG", quality=85)
    tmp.replace(out)
    return out


class SessionBridge:
    """Simulator side: publish an observation, block until the agent's command arrives (or the turn expires)."""

    def __init__(self, session_dir: str | Path, wait_s: float = 200.0):
        self.d = Path(session_dir)
        self.d.mkdir(parents=True, exist_ok=True)
        self.wait_s = wait_s

    def step(self, turn: int, images: dict, state: dict) -> dict:
        from PIL import Image
        import numpy as np
        td = self.d / f"turn_{turn:03d}"
        td.mkdir(exist_ok=True)
        paths = {}
        for cam, arr in images.items():
            f = td / f"{cam}.png"
            Image.fromarray(np.ascontiguousarray(np.asarray(arr)[..., :3]).astype("uint8")).save(f)
            paths[cam] = str(f)
        atomic_write(td / "state.json", json.dumps(dict(state, turn=turn, images=paths), indent=1))
        atomic_write(self.d / "pending.json", json.dumps(dict(turn=turn, dir=str(td))))
        if state.get("final"):
            return {"type": "ack"}
        cmd_f, t0 = self.d / f"cmd_{turn:03d}.json", time.monotonic()
        while time.monotonic() - t0 < self.wait_s:
            if cmd_f.exists():
                try:
                    cmd = json.loads(cmd_f.read_text())
                except ValueError:
                    time.sleep(0.2)
                    continue
                (self.d / f"ack_{turn:03d}").write_text(str(time.time()))
                return cmd
            time.sleep(0.25)
        (self.d / f"expired_{turn:03d}").write_text(str(time.time()))
        return {"type": "wait"}
