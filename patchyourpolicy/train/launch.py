"""Build and launch training commands for OpenWAM-alpha (simulation) and Fast-WAM (real-robot).

Supported public trainers:
  - OpenWAM-alpha: https://github.com/OpenWAM-Official/OpenWAM   (override command via PYP_OPENWAM_TRAIN)
  - Fast-WAM:      https://github.com/FastWAM/FastWAM            (override command via PYP_FASTWAM_TRAIN)

Example:
  pyp-train --recipe precision_ft --model openwam_alpha --init <base_ckpt> --data <dir> --out <dir>
  pyp-train --recipe patch_policy --model fastwam --steps 1000 --init <base_ckpt> --data <dir> --out <dir>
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
    cfg.write_text(json.dumps(dict(recipe.to_dict(), init=init, data=data), indent=2))
    manifest = str(Path(data) / "manifest.json")
    if recipe.model == "openwam_alpha":
        exe = shlex.split(os.environ.get("PYP_OPENWAM_TRAIN", "python train.py"))
        return exe + [
            "--init_ckpt", init,
            "--data_manifest", manifest,
            "--max_steps", str(recipe.steps),
            "--lr", str(recipe.lr),
            "--lr_schedule", recipe.lr_schedule,
            "--global_batch_size", str(recipe.batch_size),
            "--seed", str(recipe.seed),
            "--output_dir", out,
        ]
    if recipe.model == "fastwam":
        exe = shlex.split(os.environ.get("PYP_FASTWAM_TRAIN", "python scripts/train_fastwam.py"))
        return exe + [
            "--pretrained_path", init,
            "--dataset_manifest", manifest,
            "--max_steps", str(recipe.steps),
            "--learning_rate", str(recipe.lr),
            "--batch_size", str(recipe.batch_size),
            "--seed", str(recipe.seed),
            "--output_dir", out,
        ]
    raise ValueError(f"Unsupported model: {recipe.model}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", choices=["precision_ft", "patch_policy"], required=True)
    ap.add_argument("--model", default="openwam_alpha", choices=list(recipes.SUPPORTED_MODELS))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    r = {
        "precision_ft": lambda: recipes.precision_finetune(a.model, a.steps or 500),
        "patch_policy": lambda: recipes.patch_policy(a.model, a.steps or 500),
    }[a.recipe]()
    cmd = build(r, a.init, a.data, a.out)
    print(" ".join(shlex.quote(c) for c in cmd))
    if not a.dry_run:
        raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
