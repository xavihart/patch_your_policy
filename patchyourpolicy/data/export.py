"""Dataset export for policy fine-tuning.

Each clip is one HDF5 episode in the RoboDojo/LeRobot-style layout used by the OpenWAM and Fast-WAM loaders:
    state/left_ee_poses (T, 7)   state/right_ee_poses (T, 7)       xyz + quaternion (wxyz), env frame
    state/left_ee_joint_states (T, k)  state/right_ee_joint_states (T, k)   column 0 = gripper opening in [0, 1]
    observation/<camera>/color (T, H, W, 3) uint8                 cam_head, cam_left_wrist, cam_right_wrist
    instruction (string)                                           task prompt, or the patch mode prompt for patch clips
    agent_mask (T,) bool                                           True where the agent (not the base) controlled the robot
The action target of step t is the state of step t+1 (end-effector actions), as in the base policy's training data.

A dataset is a directory of clip files plus manifest.json:
    {"clips": [{"file": "clip_00001.hdf5", "kind": "pickplace", "prompt": "...", "n": 154, "source": "repair"}, ...],
     "weights": {"expert": 0.7, "corrections": 0.3}  or per-kind frame weights for patch training}
"""
from __future__ import annotations

import json
from pathlib import Path


def write_manifest(out_dir: str | Path, clips: list[dict], weights: dict[str, float]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "manifest.json"
    p.write_text(json.dumps(dict(clips=clips, weights=weights), indent=1))
    return p


def write_clip(path: str | Path, arrays: dict, instruction: str, attrs: dict | None = None) -> None:
    import h5py
    with h5py.File(path, "w") as f:
        for k, v in arrays.items():
            f.create_dataset(k, data=v, compression="gzip" if getattr(v, "ndim", 0) >= 3 else None)
        f.create_dataset("instruction", data=instruction)
        for k, v in (attrs or {}).items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
