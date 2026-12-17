"""Cut teacher repairs into training clips.

A clip starts at the takeover (after re-init) and ends shortly after the repair is verified (`tail` steps), never containing
the base's own erroneous steps before the takeover. Optionally a repair is split into sub-units at gripper events
(e.g. screws: pick -> place on bolt -> screw), or approach and release are merged into one clip so that the release is
learned as a function of the approach, not of elapsed time (which otherwise teaches premature releases).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Clip:
    start: int
    end: int          # exclusive
    kind: str
    prompt: str = ""

    @property
    def n(self) -> int:
        return self.end - self.start


def gripper_events(G: np.ndarray, thr: float = 0.02) -> list[tuple[int, str]]:
    """(t, 'close'|'open') at the start of each gripper motion."""
    d = np.diff(G)
    ev, prev = [], 0
    for t, v in enumerate(d):
        s = 0 if abs(v) <= thr else (1 if v > 0 else -1)
        if s != 0 and s != prev:
            ev.append((t + 1, "open" if s > 0 else "close"))
        prev = s
    return ev


def repair_clip(takeover: int, verified: int, T: int, tail: int = 10, kind: str = "repair", prompt: str = "") -> Clip:
    return Clip(start=takeover, end=min(T, verified + tail), kind=kind, prompt=prompt)


def split_subunits(clip: Clip, G: np.ndarray, names=("pick", "place", "screw"), merge_approach_release: bool = False) -> list[Clip]:
    """Split a repair clip at gripper events: [start, first close] + grasp -> 'pick' until the lift ends at the next motion,
    up to the next open -> 'place', remainder -> 'screw' (or task-specific last unit). With merge_approach_release the pick
    and place units become one 'pickplace' clip ending at the release."""
    ev = [(t, k) for t, k in gripper_events(G[clip.start:clip.end]) if 0 < t < clip.n]
    close = next((t for t, k in ev if k == "close"), None)
    open_ = next((t for t, k in ev if k == "open" and (close is None or t > close)), None)
    if close is None or open_ is None:
        return [Clip(clip.start, clip.end, names[-1], clip.prompt)]
    a, b = clip.start + close, clip.start + open_
    lift_end = a + max(1, (b - a) // 3)
    if merge_approach_release:
        return [Clip(clip.start, b + 1, "pickplace", clip.prompt), Clip(b + 1, clip.end, names[2], clip.prompt)]
    return [Clip(clip.start, lift_end, names[0], clip.prompt), Clip(lift_end, b + 1, names[1], clip.prompt),
            Clip(b + 1, clip.end, names[2], clip.prompt)]


def frame_weights(clips: list[Clip], floors: dict[str, float] | None = None) -> dict[str, float]:
    """Sampling weight per clip kind proportional to its total frames, with optional per-kind floors, normalised to 1.
    (Weighting by clip count over-samples short clips, e.g. 25-step place clips, and under-samples long screw clips.)"""
    tot: dict[str, int] = {}
    for c in clips:
        tot[c.kind] = tot.get(c.kind, 0) + c.n
    s = sum(tot.values()) or 1
    w = {k: v / s for k, v in tot.items()}
    for k, f in (floors or {}).items():
        if k in w:
            w[k] = max(w[k], f)
    z = sum(w.values())
    return {k: round(v / z, 4) for k, v in w.items()}
