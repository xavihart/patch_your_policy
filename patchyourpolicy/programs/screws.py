"""Fasten screws: put each nut on the bolt of the same colour and screw it down, then return home."""
from ..agent.failure_mode import Category, FailureMode, register

STALL_W, HOME_W = 600, 60   # trigger replay: shorter stall windows fire on base successes


@register("screws")
class NutHeldOffAxis(FailureMode):
    name, category = "nut_held_off_axis", Category.PRECISION
    def trigger(self, s):
        return s.held("nut") and s.near("nut", "bolt") and s.flag("off_axis", "nut")
    def repair(self, sk, s):
        sk.call("guide_nut", "nut", "bolt"); sk.call("seat", "nut"); sk.release()
    def done(self, s):
        return s.flag("on_bolt", "nut")


@register("screws")
class NoProgress(FailureMode):
    name, category, budget = "no_progress", Category.RECOVERY, 900
    prompt = "Fasten the {pos} nut: pick it up, put it on the bolt of the same colour and screw it down, then release it."
    def trigger(self, s):
        return s.no_score_rise(STALL_W) or (s.flag("all_nuts_done") and not s.at_home(HOME_W))
    def repair(self, sk, s):
        sk.reinit()
        n = s.objects("unfinished_nut")[0]
        sk.pick(n, kind="nut"); sk.call("guide_nut", n, f"bolt_of:{n}"); sk.call("screw", n); sk.release(); sk.home()
        self._nut = n
    def done(self, s):
        return s.flag("threaded", getattr(self, "_nut", None)) and s.grippers_open()
