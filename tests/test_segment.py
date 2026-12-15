import numpy as np

from patchyourpolicy.data.segment import Clip, frame_weights, gripper_events, split_subunits


def test_gripper_events():
    G = np.array([1, 1, 0.5, 0, 0, 0, 0.5, 1, 1])
    assert gripper_events(G) == [(2, "close"), (6, "open")]


def test_split_and_merge():
    G = np.array([1.0] * 10 + [0.0] * 30 + [1.0] * 20)
    clip = Clip(0, 60, "repair")
    parts = split_subunits(clip, G)
    assert [p.kind for p in parts] == ["pick", "place", "screw"]
    assert parts[0].start == 0 and parts[-1].end == 60
    merged = split_subunits(clip, G, merge_approach_release=True)
    assert [p.kind for p in merged] == ["pickplace", "screw"]
    assert merged[0].end == parts[1].end


def test_frame_weights_floor():
    clips = [Clip(0, 25, "place"), Clip(0, 70, "pick"), Clip(0, 200, "screw")]
    w = frame_weights(clips, floors={"screw": 0.7})
    assert abs(sum(w.values()) - 1) < 1e-3 and w["screw"] >= w["pick"] >= w["place"]
