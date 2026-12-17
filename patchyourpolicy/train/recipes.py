"""Hyper-parameters used in the paper for released World Action Model backbones (OpenWAM-alpha and Fast-WAM)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

SUPPORTED_MODELS = ("openwam_alpha", "fastwam")


@dataclass
class Recipe:
    name: str
    model: str                          # "openwam_alpha" | "fastwam"
    steps: int
    lr: float = 1e-5
    lr_schedule: str = "cosine"
    batch_size: int = 64
    seed: int = 0
    mix: dict = field(default_factory=dict)   # dataset -> sampling weight
    notes: str = ""

    def __post_init__(self) -> None:
        if self.model not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model {self.model!r}; released recipes support only {SUPPORTED_MODELS}.")

    def to_dict(self) -> dict:
        return asdict(self)


def precision_finetune(model: str = "openwam_alpha", steps: int = 500) -> Recipe:
    """Continue training the base policy on 70% expert demonstrations and 30% retimed correction clips
    (clips start at the takeover and contain the in-hand correction plus the base's continuation after hand-back)."""
    return Recipe(
        "precision_ft",
        model,
        steps=steps,
        batch_size=64 if model == "openwam_alpha" else 32,
        mix={"expert": 0.7, "corrections": 0.3},
        notes="control arm: identical fine-tune on expert demonstrations only",
    )


def patch_policy(model: str = "openwam_alpha", steps: int = 500) -> Recipe:
    """Train a separate patch policy exclusively on retimed recovery clips (one policy per task, conditioned on the
    failure-mode prompt). Use 500 steps for compact clip sets and 3000 steps for sub-unit datasets."""
    return Recipe(
        "patch_policy",
        model,
        steps=steps,
        batch_size=64 if model == "openwam_alpha" else 32,
        mix={"repairs": 1.0},
        notes="frame-based per-kind weights (patchyourpolicy.data.segment.frame_weights)",
    )
