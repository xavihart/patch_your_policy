"""Prompts used by the failure-discovery harness (H1: label failed rollouts, merge them into failure modes).
The program-writing step (H2) runs as an interactive coding-agent session; PROGRAM_BRIEF is the brief it receives."""

CLASSES = """minimal_fix  - the task state is only slightly off (misaligned, off-centre, mis-hung, slightly tilted, not fully inserted) and
               could be corrected in place with one short local adjustment
reattempt    - an object was dropped, displaced or a step undone, but the object is still graspable and the step can be redone
               (re-grasp and redo the subtask)
irreversible - the scene reached a state the robot cannot get out of with normal manipulation (object off the table / out of reach,
               structure collapsed beyond repair, object wedged or lying in a pose that cannot be grasped)
stall        - nothing is broken but the policy stops making progress: freezes, hovers, oscillates, keeps missing the grasp,
               never starts the next step, wanders without engaging the object
completion   - the task (or its last step) was essentially achieved but the episode still fails at the end: does not release /
               retract / return home, or undoes the finished result"""

LABEL_PROMPT = """You are analysing a FAILED rollout of a learned robot policy (simulation).
Task: {task}
Images (read all, in time order, evenly spaced from start to end of the episode): {imgs}
{extra}
1) What went wrong? Name the failure mode (short task-specific snake_case, e.g. laptop_not_inserted_upright) and describe it.
2) When did the decisive error happen (fraction of the episode, 0-1)?
3) Put it in exactly one class:
{classes}
Answer ONLY JSON: {{"failure_mode": "...", "description": "<one sentence>", "onset": 0-1, "class": "<one of the 5>", "confidence": 0-1}}"""

CANON_PROMPT = """Below are failure labels written for individual failed rollouts of robot policies on the task "{task}".
Each line: id | failure_mode | class | description.
{lines}
Merge them into at most 6 canonical failure modes for this task (group modes that describe the same physical failure,
regardless of wording). For each canonical mode give a short snake_case name, a one-line definition, and its class (one of
minimal_fix, reattempt, irreversible, stall, completion: the class most of its members got, or the most accurate one).
Then assign EVERY id to one canonical mode.
Answer ONLY JSON: {{"modes": [{{"name": "...", "definition": "...", "class": "..."}}], "assign": {{"<id>": "<mode name>", ...}}}}"""

PROGRAM_BRIEF = """For each canonical failure mode of task "{task}", write one FailureMode class (see patchyourpolicy.agent.failure_mode):
- trigger(state) -> bool: a causal predicate on the current scene state that detects the failure early (it must hold for
  `hold` consecutive checks). It must be selective: it may fire on at most 5-10% of successful base rollouts.
- category: PRECISION if the failure is caught while the object is still held (a correction makes the step precise and the
  base continues), RECOVERY if it happens after the object was released (the scene must be repaired).
- repair(skills, state): compose the provided skills to correct or repair the scene from the triggered state.
- done(state) -> bool: the repaired state; control is handed back after it holds for `done_hold` steps.
Calibrate thresholds by replaying the triggers on recorded base rollouts, and verify every repair with the task checker.
Only training layouts may be used. Skills: {skills}. State predicates: {predicates}."""

TASK_DESC = {
    "storage": "hang the headset on its stand, close the laptop and put it upright into the vertical rack, then return both arms home",
    "stack": "stack three cubes into one tower (each centred on the one below), then open the grippers and return both arms home",
    "mug": "pick up the mug and hang it by its handle on a peg of the mug tree, then return home",
    "insert": "insert the tubes upright into the holes of the rack, then return home",
    "screws": "put each nut on the bolt of the same colour and screw it down, then return both arms home",
}
