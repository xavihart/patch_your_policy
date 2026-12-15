import numpy as np

from patchyourpolicy.data.retime import idle_cap, motion, retime_indices, stats


def arms_from(xyz, grip=None):
    T = len(xyz)
    q = np.tile([1.0, 0, 0, 0], (T, 1))
    P = np.hstack([np.asarray(xyz, float), q])
    G = np.ones(T) if grip is None else np.asarray(grip, float)
    still = np.hstack([np.zeros((T, 3)), q])
    return [(P, G), (still, np.ones(T))]


def test_motion_translation():
    a = arms_from([[0, 0, 0], [0.003, 0, 0], [0.003, 0.004, 0]])
    assert np.allclose(motion(a), [0.003, 0.004])


def test_idle_cap_removes_pauses_keeps_ends():
    xyz = [[0, 0, 0]] + [[0.005 * i, 0, 0] for i in range(1, 4)] + [[0.015, 0, 0]] * 10 + [[0.02, 0, 0]]
    a = arms_from(xyz)
    ix = idle_cap(a, cap=1)
    assert ix[0] == 0 and ix[-1] == len(xyz) - 1
    assert stats(a, ix)["idle_pct"] < stats(a)["idle_pct"]
    assert len(ix) < len(xyz)


def test_event_keep_preserves_release_dwell():
    T = 30
    xyz = [[0.0, 0, 0]] * T
    grip = [0.0] * 15 + [1.0] * 15          # release at t=15, arm still
    a = arms_from(xyz, grip)
    kept = set(idle_cap(a, cap=0, event_keep=3))
    assert {13, 14, 15, 16, 17} <= kept


def test_agent_mask_keeps_base_steps():
    xyz = [[0.0, 0, 0]] * 20
    a = arms_from(xyz)
    mask = np.array([False] * 10 + [True] * 10)
    ix = retime_indices(a, cap=0, agent_mask=mask)
    assert set(range(10)) <= set(ix)
