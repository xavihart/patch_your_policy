# Data format

Clips are HDF5 episodes (see `patchyourpolicy/data/export.py`):

| key | shape | meaning |
|---|---|---|
| `state/{left,right}_ee_poses` | (T, 7) | end-effector xyz + quaternion (wxyz), environment frame |
| `state/{left,right}_ee_joint_states` | (T, k) | column 0 = gripper opening in [0, 1] |
| `observation/<camera>/color` | (T, H, W, 3) | `cam_head`, `cam_left_wrist`, `cam_right_wrist` |
| `instruction` | string | task prompt; the failure-mode prompt for patch clips |
| `agent_mask` | (T,) bool | True where the agent controlled the robot (only these steps are retimed) |

The action target at step t is the end-effector state at t+1, the same convention as the base policy's demonstrations.

A dataset directory holds the clips and a `manifest.json`:

```json
{"clips": [{"file": "clip_00001.hdf5", "kind": "pickplace", "prompt": "...", "n": 154, "source": "repair"}],
 "weights": {"pickplace": 0.25, "screw": 0.75}}
```

* Precision fine-tuning: expert demonstrations 70% + correction clips 30% (clips start at the takeover; the base's own erroneous
  steps before the takeover are never included).
* Patch policy: repair clips only, per-kind weights proportional to frames (`data.segment.frame_weights`).
