"""The program interface the coding agent writes, one class per failure mode.

A FailureMode is a *teacher*: run on training layouts it produces trajectories (corrections or repairs). At test time the
trigger and done test switch control between the base policy and the trained patch policy; the repair code itself does not act.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Category(str, Enum):
    PRECISION = "precision"   # caught while the object is held -> correction clips -> precision fine-tuning of the base
    RECOVERY = "recovery"     # after release -> repair clips -> trained patch policy


class FailureMode:
    """Subclass and implement trigger / repair / done. `hold`: consecutive checks before the trigger fires;
    `done_hold`: steps the repaired state must hold before hand-back; `budget`: max steps for one repair."""
    name: str = "failure_mode"
    category: Category = Category.RECOVERY
    prompt: str = ""          # mode prompt given to the patch policy
    hold: int = 1
    done_hold: int = 15
    budget: int = 450

    def trigger(self, s: Any) -> bool:
        raise NotImplementedError

    def repair(self, skills: Any, s: Any) -> None:
        raise NotImplementedError

    def done(self, s: Any) -> bool:
        raise NotImplementedError


@dataclass
class AcceptanceRules:
    """Rules the harness enforces before a program's trajectories are admitted (see the paper's appendix)."""
    max_false_fire: float = 0.10     # fraction of successful base rollouts on which the trigger may fire
    min_recall: float = 0.80
    budget_margin: float = 1.3       # steps left at fire >= margin x (repair length + re-init)
    reinit_steps: int = 24
    stable_steps: int = 15           # a repair counts only if the repaired state holds this long
    require_other_objects_intact: bool = True

    def check_trigger(self, recall: float, false_fire: float) -> list[str]:
        errs = []
        if recall < self.min_recall:
            errs.append(f"recall {recall:.2f} < {self.min_recall}")
        if false_fire > self.max_false_fire:
            errs.append(f"false-fire {false_fire:.2f} > {self.max_false_fire}")
        return errs

    def fits_budget(self, steps_left: float, repair_len: float) -> bool:
        return steps_left >= self.budget_margin * (repair_len + self.reinit_steps)


@dataclass
class Registry:
    modes: dict[str, list[FailureMode]] = field(default_factory=dict)

    def add(self, task: str, mode: FailureMode) -> None:
        self.modes.setdefault(task, []).append(mode)

    def for_task(self, task: str) -> list[FailureMode]:
        return list(self.modes.get(task, []))


REGISTRY = Registry()


def register(task: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        REGISTRY.add(task, cls())
        return cls
    return deco
