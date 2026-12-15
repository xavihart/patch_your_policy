"""Agent-generated failure-mode programs for the five RoboDojo tasks and the two real-robot tasks.
They are teachers: running them on training layouts generates correction clips (precision fine-tuning) and repair clips
(patch-policy training). Importing a task module registers its modes in patchyourpolicy.agent.failure_mode.REGISTRY."""
from . import insert, mug, real, screws, stack, storage  # noqa: F401  (registration side effects)
