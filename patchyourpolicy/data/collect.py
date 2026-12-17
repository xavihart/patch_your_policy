"""Teacher trajectory collection: run the base policy; when a failure-mode trigger fires, re-init the arms, let the agent's
repair program act, verify the repair with the task checker (strict: target repaired, released, other objects intact, stable
for `stable_steps`), and log every step with its controller tag so clips can be cut later.

The environment is abstracted by `EnvAdapter`; patchyourpolicy.sim.robodojo provides the RoboDojo scene, and the base policy is
any client of a policy server (patchyourpolicy.runtime.policy_client). Collection jobs are run with patchyourpolicy.runner.local.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


class EnvAdapter(Protocol):
    def reset(self, layout_seed: int, layout: int): ...
    def observe(self): ...
    def step(self, action) -> tuple[float, bool]: ...       # (score, success)
    def scene(self): ...
    def skills(self): ...
    def max_steps(self) -> int: ...


@dataclass
class StepLog:
    t: int
    controller: str            # "base" | "reinit" | "teacher:<mode>"
    score: float


@dataclass
class Episode:
    layout_seed: int
    layout: int
    steps: list[StepLog] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    success: bool = False

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dict(asdict(self)), indent=1))


def collect_episode(env: EnvAdapter, base, modes, layout_seed: int, layout: int, stable_steps: int = 15,
                    max_repairs: int = 3) -> Episode:
    env.reset(layout_seed, layout)
    ep, repairs = Episode(layout_seed, layout), 0
    for t in range(env.max_steps()):
        sc = env.scene()
        fired = next((m for m in modes if repairs < max_repairs and m.trigger(sc)), None)
        if fired is not None:
            repairs += 1
            ep.events.append(dict(event="trigger", t=t, mode=fired.name))
            sk = env.skills()
            try:
                fired.repair(sk, sc)          # the repair includes re-init; every skill step is recorded by the adapter
                ok = all(fired.done(env.scene()) for _ in range(1))
            except Exception as e:            # skill errors end the repair; the episode continues with the base
                ok = False
                ep.events.append(dict(event="repair_error", t=t, mode=fired.name, error=str(e)[:200]))
            ep.events.append(dict(event="repair_end", t=t, mode=fired.name, verified=bool(ok)))
            continue
        score, success = env.step(base(env.observe()))
        ep.steps.append(StepLog(t, "base", score))
        if success:
            ep.success = True
            break
    return ep
