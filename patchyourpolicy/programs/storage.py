"""Storage: hang the headset on its stand, close the laptop and put it upright into the rack."""
from ..agent.failure_mode import Category, FailureMode, register


@register("storage")
class LaptopTiltedAtRack(FailureMode):
    name, category, prompt = "laptop_tilted_at_rack", Category.PRECISION, ""
    def trigger(self, s):
        return s.held("laptop") and s.flag("closed", "laptop") and s.near("laptop", "rack") and s.tilt("laptop") > 10
    def repair(self, sk, s):
        sk.call("align", "laptop", "rack_slot", upright=True); sk.call("lower_into", "laptop", "rack_slot"); sk.release()
    def done(self, s):
        return s.goal_ok("laptop")


@register("storage")
class HeadsetHeldOverStand(FailureMode):
    name, category = "headset_held_over_stand", Category.PRECISION
    def trigger(self, s):
        return s.held("headset") and s.near("headset", "stand") and not s.flag("band_over_cradle", "headset")
    def repair(self, sk, s):
        sk.call("align", "headset.band", "cradle"); sk.release()
    def done(self, s):
        return s.flag("on_cradle", "headset")


@register("storage")
class LaptopLeaningInRack(FailureMode):
    name, category = "laptop_leaning_in_rack", Category.RECOVERY
    prompt = ("Recover the leaning closed laptop in the rack: grasp its edge, straighten and seat it upright, and release it. "
              "Leave the headset unchanged.")
    def trigger(self, s):
        return (s.released("laptop") and s.released("headset") and s.flag("closed", "laptop")
                and s.flag("inside_rack", "laptop") and s.tilt("laptop") > 15)
    def repair(self, sk, s):
        sk.reinit(); sk.call("reseat_laptop"); sk.home()
    def done(self, s):
        return s.tilt("laptop") <= 10 and s.goal_ok("laptop")


@register("storage")
class HeadsetOffCradle(FailureMode):
    name, category = "headset_off_cradle", Category.RECOVERY
    prompt = ("Recover the misplaced headset on the stand: re-grasp it, align the headband bridge with the support cradle, and "
              "release it. Leave the laptop unchanged.")
    def trigger(self, s):
        return (s.released("headset") and not s.flag("on_cradle", "headset") and s.dist_xy("headset", "stand") < 0.12
                and s.tilt("headset") < 40)
    def repair(self, sk, s):
        sk.reinit(); sk.call("rehang_stand"); sk.home()
    def done(self, s):
        return s.flag("on_cradle", "headset")
