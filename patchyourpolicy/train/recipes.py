"""Hyper-parameters used in the paper. All runs initialise from the task's base policy checkpoint."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Recipe:
    name: str
    model: str                          # "openwam_alpha" | "pi05"
    steps: int
    lr: float = 1e-5
    lr_schedule: str = "cosine"
    batch_size: int = 64
    seed: int = 0
    mix: dict = field(default_factory=dict)   # dataset -> sampling weight
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def precision_finetune(model: str = "openwam_alpha") -> Recipe:
    """Continue training the base on 70% expert demonstrations and 30% retimed correction clips (clips start at the takeover,
    contain the agent's correction and the base's continuation after hand-back)."""
    return Recipe("precision_ft", model, steps=500, batch_size=64 if model == "openwam_alpha" else 128,
                  mix={"expert": 0.7, "corrections": 0.3},
                  notes="control arm: the same fine-tune on expert demonstrations only")


def patch_policy(model: str = "openwam_alpha", steps: int = 500) -> Recipe:
    """Train the patch policy only on retimed repair clips (one policy per task, conditioned on the failure-mode prompt).
    500 steps for small clip sets; 3000 steps with sub-unit / merged approach+release clips and frame-based weights."""
    return Recipe("patch_policy", model, steps=steps, batch_size=64 if model == "openwam_alpha" else 128,
                  mix={"repairs": 1.0}, notes="frame-based per-kind weights (patchyourpolicy.data.segment.frame_weights)")


def base_finetune_pi05(steps: int) -> Recipe:
    """pi0.5 base: pretrained pi05_base fine-tuned on 100 expert demonstrations per task (2k-10k steps, chosen on a separate
    validation block of layouts)."""
    return Recipe("pi05_base_ft", "pi05", steps=steps, batch_size=128, mix={"expert": 1.0})
