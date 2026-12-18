<div align="center">

# Patch Your Policy
### From Failure Diagnosis to Robot Policy Improvement with Coding Agents

[**Haotian Xue**](https://xavihart.github.io/)<sup>1,3,*</sup> &nbsp;·&nbsp; [**Zeqi Gu**](https://www.cs.cornell.edu/~zeqigu/)<sup>1</sup> &nbsp;·&nbsp; [**Xiaodong Wang**](https://www.linkedin.com/in/xiaodong-wang-70b521162/)<sup>2</sup> &nbsp;·&nbsp; [**Jia-Wei Liu**](https://jia-wei-liu.github.io/)<sup>1,†</sup>

<sup>1</sup>Meta Reality Labs Research &nbsp;&nbsp;·&nbsp;&nbsp; <sup>2</sup>Meta FAIR &nbsp;&nbsp;·&nbsp;&nbsp; <sup>3</sup>Georgia Institute of Technology  
<sub><sup>*</sup>Work done during an internship at Meta &nbsp;·&nbsp; <sup>†</sup>Corresponding author</sub>

<br/>

[**Paper (arXiv, soon)**](#citation) &nbsp;·&nbsp; [**Project Page**](https://xavihart.github.io/patch_your_policy/) &nbsp;·&nbsp; [**Method**](#method-diagnose-repair-improve) &nbsp;·&nbsp; [**Model Zoo (OpenWAM & Fast-WAM)**](#benchmark-results--model-zoo) &nbsp;·&nbsp; [**Quickstart**](#quickstart)

</div>

<p align="center">
  <img src="assets/hero_card.svg" width="100%" alt="Patch Your Policy TL;DR and Headline Metrics"/>
</p>

---

## Overview

### Why patch a fast policy instead of controlling with an LLM?

Frontier coding and multimodal agents can reason over visual rollouts and even control robots step by step—but direct LLM control is far too slow for real-time manipulation (**5.8 min vs. 38 s** per repair, **~9× slower**). Meanwhile, fast World Action Models (**OpenWAM-α**, **Fast-WAM**) execute smoothly in milliseconds yet fail in two recurring physical regimes:

1. **Type 1 — In-Hand Precision Errors:** Lack of fine alignment precision right before release (e.g., missing a narrow laptop slot or jamming a test tube against a rack rim).
2. **Type 2 — Post-Release Failures:** An object slips off a stand, falls short of a peg, or gets knocked over after release, leaving the scene outside the base policy's training distribution.

Naively fine-tuning the base policy on raw agent repairs degrades performance due to **planner pauses** (`42%` static frames → `0%` success on Storage) and **action distribution shift** (`48–85%` out-of-distribution recovery actions, dropping Stack Blocks from `49% → 24%`). **Patch Your Policy** resolves both mismatches offline and runs at test time with **zero LLM calls**.

---

## Method: Diagnose, Repair, Improve

<p align="center">
  <img src="assets/pipeline.svg" width="100%" alt="Patch Your Policy Architecture (Paper Figure 2)"/>
</p>

| Stage | What Happens Offline | Output Artifact |
| :--- | :--- | :--- |
| **01 · Diagnose** (`agent/`) | Inspects failed training rollouts (keyframes + task-checker telemetry) and clusters recurring failures into canonical **Type 1 Precision** vs. **Type 2 Recovery** modes. | Canonical failure modes |
| **02 · Repair & Retime** (`programs/`, `data/`) | Synthesizes executable `trigger / repair / done` classes using kinematic robot skills (`sim/skills.py`), calibrates causal triggers (`FP ≤ 5%`), and **arc-length retimes** verified clips to policy speed. | Speed-aligned HDF5 clips + `manifest.json` |
| **03 · Improve & Deploy** (`train/`, `runtime/`) | **Type 1** clips directly fine-tune the **base policy** (`70/30` expert/correction mix); **Type 2** clips train a separate **patch policy** invoked on demand after a smooth arm re-initialization. | **Precision-FT Base** + **Trained Patch Policy** (`0 LLM` online) |

---

## Benchmark Results & Model Zoo

<p align="center">
  <img src="assets/wam_results.svg" width="100%" alt="Held-Out Success Rate for OpenWAM-alpha and Fast-WAM"/>
</p>

### Held-Out Evaluation (`OpenWAM-α` Simulation & `Fast-WAM` Real Robot)

All evaluations use unseen held-out layouts under **identical episode step budgets** and **zero LLM calls at test time**:

| Domain & Task | Backbone | Base | + Precision FT | + Patch Policy | + Both (Full) | Checkpoint ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Storage** *(Sim · 55 layouts)* | OpenWAM-α | 49% | 64% *(+15)* | 49% | **73%** *(+24)* | `openwam-alpha-storage-{precision-ft,patch}` |
| **Stack Blocks** *(Sim · 55 layouts)* | OpenWAM-α | 49% | 53% *(+4)* | **78%** *(+29)* | 76% *(+27)* | `openwam-alpha-stack-patch` |
| **Hang Mug** *(Sim · 30 layouts)* | OpenWAM-α | 67% | 60% | **80%** *(+13)* | 70% *(+3)* | `openwam-alpha-mug-patch` |
| **Insert Tubes** *(Sim · 55 layouts)* | OpenWAM-α | 35% | 25% | **45%** *(+10)* | 44% *(+9)* | `openwam-alpha-insert-patch` |
| **Fasten Screws** *(Sim · 55 layouts)* | OpenWAM-α | 5% | 2% | **36%** *(+31)* | **36%** *(+31)* | `openwam-alpha-screws-patch` |
| **Mean (5 Sim Tasks)** | **OpenWAM-α** | **41%** | **41%** | **58%** *(+17)* | **60%** *(+19)* | — |
| **Stack Cups** *(Real · Franka DROID)* | Fast-WAM | 25% | 25% | **67%** *(+42)* | **67%** *(+42)* | `fastwam-real-cups-patch` |
| **Stack Lego** *(Real · Franka DROID)* | Fast-WAM | 25% | 30% *(+5)* | 70% *(+45)* | **80%** *(+55)* | `fastwam-real-lego-precision-and-patch` |
| **Mean (2 Real Tasks)** | **Fast-WAM** | **25%** | **28%** *(+3)* | **69%** *(+44)* | **74%** *(+49)* | — |

> **Release Scope & Compliance:**
> - **Released Model Families:** Only **OpenWAM-α** and **Fast-WAM** checkpoints are released (see [`docs/checkpoints.md`](docs/checkpoints.md) and [`configs/checkpoints.json`](configs/checkpoints.json)). No `π0.5` / `openpi` checkpoints are distributed.
> - **Zero Third-Party LLM Traces:** No traces, transcripts, or checkpoints generated by proprietary LLMs (including Claude Opus 5.5) are included. All released weights are trained exclusively on human demonstrations and local kinematic motion-primitive rollouts (`patchyourpolicy/sim/skills.py`). Users run offline diagnosis (`pyp-discover`) with their own VLM/LLM endpoint via `PYP_LLM_CMD`.

---

## Repository Organization

```text
patch_your_policy/
├── assets/                     # Vector pipeline diagram (Fig. 2) & benchmark charts
├── configs/
│   ├── checkpoints.json        # OpenWAM-α & Fast-WAM checkpoint manifest + policy rules
│   └── tasks/                  # Per-task triggers, budgets & recipes (5 RoboDojo + 2 real tasks)
├── docs/
│   ├── checkpoints.md          # Model zoo & checkpoint release audit guide
│   └── data_format.md          # HDF5 clip schema & manifest weighting specification
├── patchyourpolicy/
│   ├── agent/                  # Stage 1–2: provider-agnostic rollout diagnosis (H1), FailureMode API & E2E bridge
│   ├── programs/               # Reference FailureMode definitions (trigger / repair / done) across all 7 tasks
│   ├── sim/                    # RoboDojo kinematic skills library, scene adapter & nut-grasp alignment fix
│   ├── data/                   # Teacher rollout collector, sub-unit segmentation, arc-length retiming & HDF5 export
│   ├── train/                  # OpenWAM-α & Fast-WAM training recipes, launcher & checkpoint policy auditor
│   ├── runtime/                # Closed-loop controller (Base <-> Re-Init <-> Patch), causal triggers & WS client
│   ├── eval/                   # RoboDojo seed-2 evaluator, G0 trigger replay, G1 unit eval & McNemar test
│   └── runner/                 # Lightweight multi-GPU local job scheduler
├── scripts/
│   ├── robot                   # Step-by-step robot CLI entrypoint for local simulator sessions
│   ├── run_e2e_agent.sh        # Provider-agnostic step-by-step agent evaluation wrapper
│   └── stage_checkpoints.py    # Audit & stage OpenWAM-α / Fast-WAM checkpoints for release
└── tests/                      # Simulator-free unit & release-compliance test suite
```

---

## Installation

```bash
git clone https://github.com/xavihart/patch_your_policy.git
cd patch_your_policy
pip install -e ".[sim,dev]"
pytest
```

For full simulation and training, install the upstream benchmark and World Action Model backbones (each governed by its own license):

- **RoboDojo** (simulation benchmark, assets & expert demos): [robodojo-benchmark/RoboDojo](https://github.com/robodojo-benchmark/RoboDojo)
- **OpenWAM-α** (simulated bimanual backbone & trainer): [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)
- **Fast-WAM** (real-robot Franka DROID backbone & trainer): [FastWAM/FastWAM](https://github.com/FastWAM/FastWAM)

---

## Quickstart

### 1. Offline Failure Discovery (`H1`)
Configure `PYP_LLM_CMD` to any VLM/LLM CLI that accepts a prompt string and prints JSON:
```bash
export PYP_LLM_CMD="your-vlm-cli --model your-model"
pyp-discover label --rollouts rollouts.json --out outputs/labels.json
pyp-discover merge --labels outputs/labels.json --out outputs/canon.json
```

### 2. Offline Trigger Replay & Calibration (`G0`)
Verify that triggers detect failures with sufficient remaining step budget while keeping false-fire rates `≤ 5%` on base successes:
```bash
pyp-replay base_traces.json --E 1 --S 320 --repair-len 73 --units 2
```

### 3. Collect Kinematic Repairs & Arc-Length Retime
Cut verified teacher segments (`patchyourpolicy/data/segment.py`) and resample step timing by end-effector arc length (`docs/data_format.md`):
```bash
pyp-retime raw_clip.hdf5 retimed_clip.hdf5 --cap 1
```

### 4. Train Precision-FT Base & Separate Patch Policy (`OpenWAM-α` / `Fast-WAM`)
```bash
# Precision fine-tuning of the base policy (70% expert + 30% retimed in-hand corrections)
pyp-train --recipe precision_ft --model openwam_alpha \
  --init /path/to/openwam_base --data ./datasets/storage_corr --out ./runs/storage_prec_ft

# Separate recovery patch policy (100% retimed recovery units, 3000 steps)
pyp-train --recipe patch_policy --model openwam_alpha --steps 3000 \
  --init /path/to/openwam_base --data ./datasets/stack_repairs --out ./runs/stack_patch
```

### 5. Closed-Loop Zero-LLM Evaluation & Checkpoint Audit
- **Closed-loop execution:** `patchyourpolicy.runtime.controller.PatchedPolicy` runs the base policy, executes a smooth physical `reinit` when a causal trigger fires, queries the trained patch policy until `done()` holds for `done_hold` steps, and hands control back to the base policy (`eval/robodojo.py`, `eval/stats.py`).
- **Audit checkpoints prior to release:**
  ```bash
  pyp-stage-ckpts --audit-dir ./runs/stack_patch --family openwam_alpha
  ```

---

## License

Code in this repository is released under the [MIT License](LICENSE). Please review the upstream licenses of **RoboDojo**, **OpenWAM**, and **Fast-WAM** before redistributing benchmark assets or derived model weights.

## Citation

```bibtex
@article{xue2026patchyourpolicy,
  title   = {Patch Your Policy: From Failure Diagnosis to Robot Policy Improvement with Coding Agents},
  author  = {Xue, Haotian and Gu, Zeqi and Wang, Xiaodong and Liu, Jia-Wei},
  journal = {arXiv preprint},
  year    = {2026}
}
```
