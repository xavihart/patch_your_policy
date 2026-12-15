"""Stack blocks: stack three cubes into one tower, open the grippers, return home."""
from ..agent.failure_mode import Category, FailureMode, register

STALL_W = 320   # stall window (steps); trigger replay: 93% recall, 0 false fires on base successes (seed-2 base traces)


@register("stack")
class StallNoStack(FailureMode):
    name, category, budget = "stall_no_stack", Category.RECOVERY, 300
    prompt = "Stack the blocks into one tower: pick the next block and place it centred on the block below, then release."
    def trigger(self, s):
        return s.no_score_rise(STALL_W) and not s.flag("any_pair_stacked")
    def repair(self, sk, s):
        sk.reinit()
        blocks = list(s.objects("block"))
        for top, base in zip(blocks[1:], blocks[:-1]):
            sk.pick(top); sk.place_on(top, base)
        sk.home()
    def done(self, s):
        return s.flag("all_stacked") and s.grippers_open()


@register("stack")
class StallThirdBlock(FailureMode):
    name, category, budget = "stall_third_block", Category.RECOVERY, 200
    prompt = "Place the remaining block centred on top of the two-block tower, then release."
    def trigger(self, s):
        return s.no_score_rise(STALL_W) and s.flag("two_stacked") and not s.flag("all_stacked")
    def repair(self, sk, s):
        sk.reinit(); third = s.objects("free_block")[0]; sk.pick(third); sk.place_on(third, "tower"); sk.release(); sk.home()
    def done(self, s):
        return s.flag("all_stacked") and s.grippers_open()
