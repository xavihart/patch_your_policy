from patchyourpolicy.agent.failure_mode import AcceptanceRules, Category, FailureMode
from patchyourpolicy.agent.e2e.hook import decide
from patchyourpolicy.agent.e2e.robot_cli import build_command
from patchyourpolicy.eval.stats import mcnemar_exact, paired, wilson
from patchyourpolicy.runtime.controller import PatchedPolicy


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(40, 1) < 1e-9
    assert abs(mcnemar_exact(8, 9) - 1.0) < 1e-9


def test_paired_and_wilson():
    a = {i: i < 5 for i in range(20)}
    b = {i: i < 15 for i in range(20)}
    r = paired(a, b)
    assert r["wins"] == 10 and r["losses"] == 0 and r["p"] < 0.01
    lo, hi = wilson(22, 30)
    assert lo < 22 / 30 < hi


def test_acceptance_rules():
    ar = AcceptanceRules()
    assert ar.check_trigger(0.93, 0.0) == []
    assert ar.fits_budget(540, 154) and not ar.fits_budget(230, 2 * 73 + 24)


def test_hook_allows_only_single_robot_command():
    ok = dict(tool_name="Bash", tool_input=dict(command="robot move --arm L --dx 0.01"))
    bad = dict(tool_name="Bash", tool_input=dict(command="robot obs && robot done"))
    assert decide(ok) is None and decide(bad)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_robot_command_clamped():
    c = build_command("move", "L", dx=0.5, dyaw=-1)
    assert c["arm"] == "left" and c["dx"] == 0.03 and c["dyaw"] == -0.2


class FakeScene:
    def __init__(self, env):
        self.env = env


class FakeEnv:
    """Toy env: the base never finishes; the 'object' falls at t=5; the patch fixes it in 3 steps."""
    def __init__(self):
        self.t, self.fixed, self.fallen = 0, 0, False

    def scene(self):
        return self

    def observe(self):
        return {}

    def step(self, a):
        self.t += 1
        if a == "base" and self.t >= 5:
            self.fallen = True
        if a == "patch":
            self.fixed += 1
        return 0.0, self.fixed >= 3 and self.t > 20


class Fallen(FailureMode):
    name, category, done_hold, budget = "fallen", Category.RECOVERY, 1, 10
    def trigger(self, s): return s.fallen and s.fixed < 3
    def done(self, s): return s.fixed >= 3


def test_controller_hands_back():
    pp = PatchedPolicy(base=lambda o: "base", patch=lambda o, p: "patch", modes=[Fallen()], reinit=lambda env, carry: 2)
    ok, log = pp.run(FakeEnv(), max_steps=40)
    whos = [s[2] for s in log.segments]
    assert whos[:4] == ["base", "reinit", "patch:fallen", "reinit"] and whos[-1] == "base"
    assert any(e["event"] == "patch_end" and e["done"] for e in log.events)
