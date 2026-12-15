"""Insert tubes: insert the tubes upright into the rack holes."""
from ..agent.failure_mode import Category, FailureMode, register


@register("insert")
class TubeNotSeated(FailureMode):
    name, category, hold = "tube_not_seated", Category.RECOVERY, 2
    prompt = "Re-grasp the misaligned tube, align it over the nearest free hole, insert it upright and release it."
    def trigger(self, s):
        for t in s.objects("tube_near_free_hole"):
            if (s.tilt(t) > 16 or s.value("xy_err", t) > 0.006) and s.tilt(t) < 30:
                self._tube = t
                return True
        return False
    def repair(self, sk, s):
        sk.reinit(); sk.call("reinsert_tube", self._tube); sk.home()
    def done(self, s):
        return s.flag("seated", self._tube) and s.tilt(self._tube) < 30
