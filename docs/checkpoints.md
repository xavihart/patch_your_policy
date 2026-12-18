# Model Zoo & Checkpoint Download Guide

Model weights (`~11.6 GB` per `π0.5` checkpoint, `~23.1 GB` per `OpenWAM-α` checkpoint) exceed GitHub's `100 MB` file-size limit, so checkpoints are hosted on Hugging Face Hub (`facebook/patch-your-policy`) and managed via `pyp-stage-ckpts` + [`configs/checkpoints.json`](../configs/checkpoints.json).

## Downloading Checkpoints

```bash
pip install huggingface_hub

# List all registered checkpoints (base, precision_ft, patch across all 5 tasks)
pyp-stage-ckpts --list

# Download all public π0.5 checkpoints into ./checkpoints/pi05/<task>/<role>
pyp-stage-ckpts --download --out ./checkpoints

# Or download a single task/role
pyp-stage-ckpts --download --task storage --role patch --out ./checkpoints
```

---

## Checkpoint Directory Layout (`./checkpoints/`)

| Task | Model | `base` | `precision_ft` | `patch` |
| :--- | :--- | :---: | :---: | :---: |
| **Storage** | `pi05`<br/>`openwam_alpha`* | `pi05/storage/base` *(10%)*<br/>`openwam_alpha/storage/base` *(49%)* | `pi05/storage/precision_ft` *(36%)*<br/>`openwam_alpha/storage/precision_ft` *(64%)* | `pi05/storage/patch` *(+Both 40%)*<br/>`openwam_alpha/storage/patch` *(+Both 73%)* |
| **Stack Blocks** | `pi05`<br/>`openwam_alpha`* | `pi05/stack/base` *(4%)*<br/>`openwam_alpha/stack/base` *(49%)* | `pi05/stack/precision_ft` *(2%)*<br/>`openwam_alpha/stack/precision_ft` *(53%)* | *(cross-model patch)*<br/>`openwam_alpha/stack/patch` *(78%)* |
| **Hang Mug** | `pi05`<br/>`openwam_alpha`* | `pi05/mug/base` *(23%)*<br/>`openwam_alpha/mug/base` *(67%)* | `pi05/mug/precision_ft` *(10%)*<br/>`openwam_alpha/mug/precision_ft` *(60%)* | `pi05/mug/patch` *(+Both 63%)*<br/>`openwam_alpha/mug/patch` *(80%)* |
| **Insert Tubes** | `pi05`<br/>`openwam_alpha`* | `pi05/insert/base` *(2%)*<br/>`openwam_alpha/insert/base` *(35%)* | `pi05/insert/precision_ft` *(2%)*<br/>`openwam_alpha/insert/precision_ft` *(25%)* | *(cross-model patch)*<br/>`openwam_alpha/insert/patch` *(45%)* |
| **Fasten Screws** | `pi05`<br/>`openwam_alpha`* | `pi05/screws/base` *(0%)*<br/>`openwam_alpha/screws/base` *(5%)* | `pi05/screws/precision_ft` *(4%)*<br/>`openwam_alpha/screws/precision_ft` *(2%)* | *(cross-model patch)*<br/>`openwam_alpha/screws/patch` *(36%)* |

*\*Under the initial release scope, `pi05` checkpoints (`public_release: true`) are distributed directly on Hugging Face Hub, while `openwam_alpha` checkpoints (`public_release: false`) can be reproduced locally using `pyp-train --model openwam_alpha` with the upstream [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) repository.*

---

## Uploading Staged Checkpoints (Maintainers)

```bash
# Audit and upload public pi05 checkpoints to Hugging Face Hub
pyp-stage-ckpts --upload-hf --src /path/to/patch_your_policy_checkpoints --repo-id facebook/patch-your-policy
```
