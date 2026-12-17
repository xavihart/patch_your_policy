"""Retime agent trajectories to the policy's speed.

Agent-controlled (scripted) motion is slow and pauses between waypoints (storage: median 2.5 mm per control step, many
near-static steps) while the demonstrations move ~5.2 mm per step. Fine-tuning on raw-speed clips teaches the policy to hover
and run out of time. We resample the agent-controlled part of each clip:

  motion m_t = max over arms of max(|dp|, 0.05 m/rad * |dtheta|, 0.05 * |dgripper|)     (rotation-aware)
  idle step  = m_t < 0.5 mm
  idle cap   : keep at most `cap` consecutive idle steps (cap 1 by default), except within +-`event_keep` steps of a gripper
               open/close event (keeps the settle dwell around grasps and releases)
  arc-length : optionally merge steps until the accumulated motion reaches `target_m`
Base-controlled steps are never resampled (pass `agent_mask`).

    pyp-retime in.hdf5 out.hdf5 [--cap 1] [--event-keep 10] [--arc-m 0]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

IDLE_M = 5e-4


def motion(arms: list[tuple[np.ndarray, np.ndarray]], ix: np.ndarray | None = None) -> np.ndarray:
    """Per-step motion between consecutive selected frames. arms: [(poses T x 7 [xyz, wxyz], gripper T), ...]."""
    out = []
    for P, G in arms:
        if ix is not None:
            P, G = P[ix], G[ix]
        tr = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1)
        q = P[:, 3:7] / np.linalg.norm(P[:, 3:7], axis=1, keepdims=True)
        rot = 2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))
        out.append(np.maximum.reduce([tr, 0.05 * rot, 0.05 * np.abs(np.diff(G))]))
    return np.maximum.reduce(out)


def event_mask(arms, n: int) -> np.ndarray:
    """True for frames within +-n steps of a gripper event (open/close start on either arm)."""
    T = len(arms[0][1])
    keep = np.zeros(T, bool)
    if n <= 0:
        return keep
    for _, G in arms:
        for t in np.where(np.abs(np.diff(G)) > 0.02)[0]:
            keep[max(0, t - n):min(T, t + n + 1)] = True
    return keep


def idle_cap(arms, cap: int = 1, event_keep: int = 0, agent_mask: np.ndarray | None = None, idle_m: float = IDLE_M) -> np.ndarray:
    """Indices to keep. Steps outside `agent_mask` (base-controlled) are always kept."""
    T = len(arms[0][1])
    m = motion(arms)
    ek = event_mask(arms, event_keep)
    agent = np.ones(T, bool) if agent_mask is None else np.asarray(agent_mask, bool)
    keep, run = [0], 0
    for t in range(1, T):
        if not agent[t] or m[t - 1] >= idle_m or ek[t]:
            keep.append(t); run = 0
        else:
            run += 1
            if run <= cap:
                keep.append(t)
    if keep[-1] != T - 1:
        keep.append(T - 1)
    return np.asarray(keep)


def arc(arms, ix: np.ndarray, target_m: float) -> np.ndarray:
    """Arc-length merging on top of a selection: keep a frame when accumulated motion reaches target_m."""
    m = motion(arms, ix)
    keep, acc = [0], 0.0
    for t in range(1, len(ix)):
        acc += m[t - 1]
        if acc >= target_m:
            keep.append(t); acc = 0.0
    if keep[-1] != len(ix) - 1:
        keep.append(len(ix) - 1)
    return ix[np.asarray(keep)]


def stats(arms, ix=None) -> dict:
    d = motion(arms, ix)
    return dict(median_mm=round(float(np.median(d)) * 1000, 2), idle_pct=round(float((d < IDLE_M).mean()) * 100, 1), n=int(len(d) + 1))


def retime_indices(arms, cap=1, event_keep=0, arc_m=0.0, agent_mask=None) -> np.ndarray:
    ix = idle_cap(arms, cap=cap, event_keep=event_keep, agent_mask=agent_mask)
    return arc(arms, ix, arc_m) if arc_m > 0 else ix


def _load_arms(h):
    return [(h[f"state/{s}_ee_poses"][()], h[f"state/{s}_ee_joint_states"][()][:, 0]) for s in ("left", "right")]


def retime_hdf5(src: str, dst: str, **kw) -> tuple[int, int]:
    import h5py
    with h5py.File(src) as h:
        arms = _load_arms(h)
        T = len(arms[0][1])
        mask = h["agent_mask"][()] if "agent_mask" in h else None
        idx = retime_indices(arms, agent_mask=mask, **kw)
        with h5py.File(dst, "w") as o:
            def copy(name, obj):
                if isinstance(obj, h5py.Dataset):
                    data = obj[()]
                    o.create_dataset(name, data=data[idx] if obj.shape and obj.shape[0] == T else data)
            h.visititems(copy)
            for k, v in h.attrs.items():
                o.attrs[k] = v
            o.attrs["retimed"] = json.dumps(dict(src=src, T_in=int(T), T_out=int(len(idx)), **kw))
    return T, len(idx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--cap", type=int, default=1); ap.add_argument("--event-keep", type=int, default=0)
    ap.add_argument("--arc-m", type=float, default=0.0)
    a = ap.parse_args(argv)
    print(*retime_hdf5(a.src, a.dst, cap=a.cap, event_keep=a.event_keep, arc_m=a.arc_m), sep=" -> ")


if __name__ == "__main__":
    main()
