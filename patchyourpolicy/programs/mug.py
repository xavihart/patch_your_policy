"""Hang mug: hang the mug by its handle on a peg of the mug tree. Failure-only triggers (no approach gating)."""
from ..agent.failure_mode import Category, FailureMode, register

NEAR = 0.10


@register("mug")
class MugReleasedShort(FailureMode):
    name, category = "mug_released_short", Category.RECOVERY
    prompt = "Hang the mug: move its handle onto the nearest free peg of the mug tree and release it."
    def trigger(self, s):   # release onset near the tree, mug not hung
        return s.held("mug") and s.flag("gripper_opening") and s.dist_xy("mug", "tree") < NEAR and not s.flag("hung", "mug")
    def repair(self, sk, s):
        sk.reinit(carry="mug"); sk.call("align", "mug.handle", "peg"); sk.release(); sk.home()
    def done(self, s):
        return s.flag("hung", "mug")


@register("mug")
class MugNotHung(FailureMode):
    name, category = "mug_not_hung", Category.RECOVERY
    prompt = "Pick up the mug and hang it by its handle on a free peg of the mug tree, then release it."
    def trigger(self, s):
        return s.flag("was_lifted", "mug") and s.released("mug") and not s.flag("hung", "mug") and s.still("mug", 5)
    def repair(self, sk, s):
        sk.reinit()
        if s.tilt("mug") > 45 or not s.flag("reachable_top_down", "mug"):
            sk.call("relocate_upright", "mug")     # tilted grasp, set the mug upright in front of the arm
        sk.call("pick_mug"); sk.call("hang", "mug"); sk.home()
    def done(self, s):
        return s.flag("hung", "mug")
