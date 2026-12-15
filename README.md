# Patch Your Policy: From Failure Diagnosis to Robot Policy Improvement with Coding Agents

Haotian Xue<sup>1,3,*</sup>, Zeqi Gu<sup>1</sup>, Xiaodong Wang<sup>2</sup>, Jia-Wei Liu<sup>1,†</sup>
<sup>1</sup>Meta Reality Labs Research, <sup>2</sup>Meta FAIR, <sup>3</sup>Georgia Institute of Technology
<sub>*Work done during an internship at Meta. †Corresponding author.</sub>

[Paper (arXiv, coming soon)]() · [Project page (coming soon)]()

<!-- overview figure: docs/overview.png (to be added) -->

A coding agent watches rollouts of a trained robot policy, identifies its recurring failure modes, and writes one program per
mode: a **trigger** (when the failure starts), a **category** (precision correction while the object is held, or recovery
after release), a **repair**, and a **done test**. Run on training layouts, the programs generate targeted trajectories that
improve the policy in two ways:

* **Precision fine-tuning**: retimed correction clips are mixed with the expert demonstrations to fine-tune the base policy.
* **Recovery patching**: retimed repair clips train a separate **patch policy**. At test time the triggers hand control to the
  patch policy (after a re-init) and back to the base once the repair is done. No LLM runs at test time, and the agent's
  programs only generate training data.

This repository contains the code. **Checkpoints are not released yet.**

## Repository layout

```
patchyourpolicy/
  agent/        failure discovery (rollout labeling + merging prompts), FailureMode interface, acceptance rules,
                end-to-end agent harness (robot CLI, one-command hook, session bridge, strict check)
  programs/     agent-generated failure-mode programs for storage, stack, mug, insert, screws and the real-robot tasks
  sim/          RoboDojo skills library, scene adapter, free-nut grasp fix
  data/         collection driver, clip segmentation (sub-units, merged approach+release), retiming, dataset export
  train/        precision fine-tuning and patch-policy recipes, launcher for the OpenWAM / openpi trainers
  runtime/      test-time controller (trigger -> re-init -> patch -> done -> hand back), triggers, release guard, policy client
  eval/         RoboDojo evaluation settings, trigger replay (G0), staged-state unit evaluation (G1), paired statistics
  runner/       local multi-GPU job runner
configs/tasks/  per-task settings (triggers, modes, budgets, recipes)
docs/           data format
tests/          unit tests that run without the simulator
```

## Installation

```bash
pip install -e ".[sim,dev]"
pytest                      # runs without the simulator
```

For simulation and training install the third-party stacks (each under its own license):

* RoboDojo: https://github.com/robodojo-benchmark/RoboDojo (benchmark, assets and expert demonstrations; see its download guide)
* OpenWAM-alpha: https://github.com/OpenWAM-Official/OpenWAM (weights: https://huggingface.co/OpenWAM)
* openpi / pi0.5: https://github.com/Physical-Intelligence/openpi
* An LLM coding-agent CLI for the harness, e.g. Claude Code (`PYP_LLM_CMD` selects the command).

## Quickstart (one stage at a time)

1. **Base rollouts.** Evaluate the base policy on training layouts and keep the failed rollouts' videos and checker summaries.
2. **Failure discovery (H1).**
   `pyp-discover label --rollouts rollouts.json --out labels.json` then `pyp-discover merge --labels labels.json --out canon.json`
3. **Programs (H2).** The agent writes FailureMode classes (see `agent/prompts.py:PROGRAM_BRIEF` and `programs/`).
   Calibrate triggers offline: `pyp-replay base_traces.json --E 1 --S 320 --repair-len 73 --units 2`.
4. **Collect trajectories.** `data/collect.py` (trigger -> re-init -> repair -> strict check) on training layouts, run with
   `pyp-run jobs.json --gpus 0,1,2,3 --cmd "python my_collect.py --job {job_json}"`.
5. **Clips and retiming.** Cut clips at the takeover (`data/segment.py`), retime agent steps (`pyp-retime in.hdf5 out.hdf5 --cap 1`),
   export a dataset with `manifest.json` (`docs/data_format.md`).
6. **Train.** `python -m patchyourpolicy.train.launch --recipe precision_ft ...` and `--recipe patch_policy ...`
   (500 steps, lr 1e-5, batch 64 for OpenWAM-alpha; 3000 steps for sub-unit patch datasets).
7. **Evaluate.** Run the patched policy (`runtime/controller.py`) on the held-out seed-2 layouts (`eval/robodojo.py`), compare with
   the base per layout (`eval/stats.py`, exact McNemar). Use `eval/g1.py` to test a patch policy on staged trigger states.

Expected outputs per stage: `labels.json`/`canon.json` (failure modes), trigger replay reports, clip datasets with manifests,
checkpoints from the public trainers, per-episode result JSONs and paired comparisons.

## License

To be decided before release (see `LICENSE`). Note that RoboDojo's README describes a non-commercial research license;
check the licenses of RoboDojo, OpenWAM, openpi and Fast-WAM before redistributing derived data or models.

## Citation

```bibtex
@article{xue2026patchyourpolicy,
  title   = {Patch Your Policy: From Failure Diagnosis to Robot Policy Improvement with Coding Agents},
  author  = {Xue, Haotian and Gu, Zeqi and Wang, Xiaodong and Liu, Jia-Wei},
  journal = {arXiv preprint},
  year    = {2026}
}
```
