from patchyourpolicy.agent.failure_mode import REGISTRY, Category
import patchyourpolicy.programs  # noqa: F401


def test_every_task_has_programs():
    for task in ("storage", "stack", "mug", "insert", "screws", "cups_real", "lego_real"):
        assert REGISTRY.for_task(task), task


def test_recovery_modes_have_prompts():
    for task, modes in REGISTRY.modes.items():
        for m in modes:
            if m.category == Category.RECOVERY:
                assert m.prompt, (task, m.name)
