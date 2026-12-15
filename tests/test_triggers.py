from patchyourpolicy.eval.replay import replay
from patchyourpolicy.runtime.triggers import Frame, fire_done_not_home, fire_event, fire_set, fire_stall


def stall_trace(n=50, rise_until=10):
    return [Frame(t=5 * i, score=min(i, rise_until)) for i in range(n)]


def test_stall_fires_after_window():
    assert fire_stall(stall_trace(), W=100) == 150
    assert fire_stall(stall_trace(), W=1000) is None


def test_event_trigger_needs_object_off_goal():
    fr = [Frame(t=5 * i, score=0) for i in range(10)]
    fr[2] = Frame(t=10, score=0, events=("release:headset",))
    assert fire_event(fr, d=2) == 20
    fr[4] = Frame(t=20, score=0, at_goal=("headset",))
    assert fire_event(fr, d=2) is None


def test_done_not_home():
    fr = [Frame(t=i, score=1, complete=True, grippers_open=True, home=False) for i in range(100)]
    assert fire_done_not_home(fr, 60) == 60
    assert fire_set(fr, S=10, H=60) == 60


def test_replay_metrics():
    fail = dict(success=False, budget=550, frames=[f.__dict__ for f in stall_trace()])
    ok = dict(success=True, budget=550, frames=[Frame(t=5 * i, score=i).__dict__ for i in range(40)])
    r = replay([fail, ok], S=100, repair_len=73, units=2)
    assert r["recall"] == 1.0 and r["false_fire"] == 0.0 and r["median_steps_left"] == 400
