"""RoboDojo held-out evaluation settings used in the paper. Training/collection uses layout seeds 0 and 1 (and, for the
labelled upper-bound runs, the evaluation layouts); final numbers use the held-out seed-2 layouts, one episode per layout.
Success is the RoboDojo task checker within the step budget."""
TASKS = {
    #  task key: (RoboDojo task name, seed-2 layouts, step budget)
    "storage": ("store_laptop_and_headphones", 55, 800),
    "stack": ("stack_blocks", 55, 550),
    "mug": ("hang_mug_single", 30, 500),
    "insert": ("insert_tubes", 55, 500),
    "screws": ("fasten_screws", 55, 1900),
}
EVAL_SEED = 2


def jobs(task: str, arm: str, seed: int = EVAL_SEED) -> list[dict]:
    name, n, budget = TASKS[task]
    return [dict(task=name, arm=arm, layout_seed=seed, layout=i, step_lim=budget, id=f"{task}_{arm}_s{seed}_l{i}") for i in range(n)]
