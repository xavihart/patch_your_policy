"""Build the training command for a recipe. The trainers are the public ones:
  OpenWAM-alpha: https://github.com/OpenWAM-Official/OpenWAM   (set PYP_OPENWAM_TRAIN to its training entrypoint)
  pi0.5 (openpi): https://github.com/Physical-Intelligence/openpi   (set PYP_OPENPI_TRAIN, e.g. "uv run scripts/train.py")
The dataset directory follows patchyourpolicy.data.export (clip files + manifest.json with sampling weights).

    python -m patchyourpolicy.train.launch --recipe precision_ft --model openwam_alpha --init <base_ckpt> --data <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from . import recipes


def build(recipe: recipes.Recipe, init: str, data: str, out: str) -> list[str]:
    cfg = Path(out) / "pyp_recipe.json"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(json.dumps(dict(recipe.to_dict(), init=init, data=data), indent=1))
    if recipe.model == "openwam_alpha":
        exe = shlex.split(os.environ.get("PYP_OPENWAM_TRAIN", "python train.py"))
        return exe + ["--init_ckpt", init, "--data_manifest", str(Path(data) / "manifest.json"), "--max_steps", str(recipe.steps),
                      "--lr", str(recipe.lr), "--lr_schedule", recipe.lr_schedule, "--global_batch_size", str(recipe.batch_size),
                      "--seed", str(recipe.seed), "--output_dir", out]
    exe = shlex.split(os.environ.get("PYP_OPENPI_TRAIN", "uv run scripts/train.py"))
    return exe + ["--config-path", str(cfg), "--exp-name", Path(out).name, "--num-train-steps", str(recipe.steps),
                  "--batch-size", str(recipe.batch_size)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", choices=["precision_ft", "patch_policy", "pi05_base_ft"], required=True)
    ap.add_argument("--model", default="openwam_alpha", choices=["openwam_alpha", "pi05"])
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--init", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    r = {"precision_ft": lambda: recipes.precision_finetune(a.model),
         "patch_policy": lambda: recipes.patch_policy(a.model, a.steps or 500),
         "pi05_base_ft": lambda: recipes.base_finetune_pi05(a.steps or 5000)}[a.recipe]()
    if a.steps:
        r.steps = a.steps
    cmd = build(r, a.init, a.data, a.out)
    print(" ".join(shlex.quote(c) for c in cmd))
    if not a.dry_run:
        raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
