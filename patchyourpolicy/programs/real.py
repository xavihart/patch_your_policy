"""Real-robot modes (DROID setup). Triggers read perception: instance segmentation, 6-DoF tracking and gripper state."""
from ..agent.failure_mode import Category, FailureMode, register

TILT = 45.0       # degrees: cup axis tilt that counts as toppled
STALL_S = 30.0    # seconds without task progress


@register("cups_real")
class ToppledCup(FailureMode):
    name, category = "toppled_cup", Category.RECOVERY
    prompt = "Stand the knocked-over cup upright."
    def trigger(self, s):
        for c in s.objects("cup"):
            if s.tilt(c) > TILT and not s.held(c):
                self._cup = c
                return True
        return False
    def repair(self, sk, s):
        sk.call("grasp_body", self._cup); sk.call("stand_upright", self._cup); sk.release()
    def done(self, s):
        return s.tilt(self._cup) < 15


@register("lego_real")
class LegoStall(FailureMode):
    name, category = "lego_stall", Category.RECOVERY
    prompt = "Stack the next block onto the tower."
    def trigger(self, s):
        return s.value("seconds_without_progress") > STALL_S
    def repair(self, sk, s):
        sk.call("stack_next_block")
    def done(self, s):
        return s.flag("stage_advanced")


@register("lego_real")
class LegoAirGrasp(FailureMode):
    name, category = "lego_air_grasp", Category.RECOVERY
    prompt = "Re-grasp the block and stack it."
    def trigger(self, s):
        return s.flag("gripper_closed_empty")
    def repair(self, sk, s):
        sk.call("stack_next_block")
    def done(self, s):
        return s.flag("stage_advanced")


@register("lego_real")
class LegoFellOff(FailureMode):
    name, category = "lego_fell_off", Category.RECOVERY
    prompt = "Put the fallen block back on the tower."
    def trigger(self, s):
        return s.flag("block_fell_off")
    def repair(self, sk, s):
        sk.call("stack_next_block")
    def done(self, s):
        return s.flag("stage_advanced")
