"""Gate G1: staged-state unit evaluation. Separates policy precision from triggering: each case restores a recorded trigger
state (object poses at the trigger, arms re-initialised as in training), then runs ONE repair unit by the teacher and by the
student patch policy on the same state. The student passes if its first-unit completion rate >= ratio x the teacher's.
Use cases from layouts whose repairs are in the training set (G1-train, fitting capacity) and from unseen trigger states
(G1, generalisation) to tell "cannot fit" from "does not generalise". Failures are logged with unit length and closest
approach to the target so that "too slow" (budget) and "imprecise" can be told apart."""
from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class UnitResult:
    case: str
    done: bool
    steps: int
    closest_err_m: float | None = None


def gate(teacher: list[UnitResult], student: list[UnitResult], ratio: float = 0.8) -> dict:
    t, s = sum(r.done for r in teacher), sum(r.done for r in student)
    bar = ratio * t
    fails = [r for r in student if not r.done]
    return dict(teacher=t, student=s, n=len(student), bar=bar, passed=s >= bar,
                student_fail_median_steps=sorted(r.steps for r in fails)[len(fails) // 2] if fails else None)


def run_cases(env, unit_runner, cases: list[dict]) -> list[UnitResult]:
    """unit_runner(env, case) -> (done, steps, closest_err_m). `env.stage(case)` restores the recorded state + re-init."""
    out = []
    for c in cases:
        env.stage(c)
        done, steps, err = unit_runner(env, c)
        out.append(UnitResult(c.get("id", str(len(out))), bool(done), int(steps), err))
    return out


def save(path: str, results: list[UnitResult]) -> None:
    json.dump([r.__dict__ for r in results], open(path, "w"), indent=1)
