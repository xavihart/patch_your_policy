"""Checkpoint release registry and policy audit for OpenWAM-alpha and Fast-WAM weights.

Release policy enforced by this module:
  1. Allowed backbones ONLY: `openwam_alpha` and `fastwam`. Any `pi0.5` / `openpi` checkpoint is rejected.
  2. Allowed training data ONLY: human teleoperation demonstrations + physics-simulator kinematic motion-primitive
     rollouts (`patchyourpolicy.sim.skills`). Any trace, transcript, or checkpoint derived from third-party LLM
     end-to-end control (e.g. Opus / Claude traces) is rejected.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

ALLOWED_FAMILIES = ("openwam_alpha", "fastwam")

FORBIDDEN_PATH_RE = re.compile(
    r"(pi0\.?5|pi_05|openpi|paligemma|"
    r"opus|claude|anthropic|e2ecraw|e2ecrt|e2ek25|opusrec|"
    r"tool_calls\.jsonl|labels\.json|canon\.json)",
    re.IGNORECASE,
)

FORBIDDEN_MANIFEST_RE = re.compile(
    r"(pi0\.?5|pi_05|openpi|claude|opus|anthropic|e2e_agent)",
    re.IGNORECASE,
)


def audit_checkpoint_dir(ckpt_dir: str | Path, family: str) -> list[str]:
    """Return a list of policy violations found in `ckpt_dir` (empty list == clean)."""
    errors: list[str] = []
    if family not in ALLOWED_FAMILIES:
        errors.append(f"disallowed model family {family!r}; only {ALLOWED_FAMILIES} may be released")

    root = Path(ckpt_dir)
    if FORBIDDEN_PATH_RE.search(str(root)):
        errors.append(f"forbidden token in checkpoint path: {root.name}")
    if not root.exists():
        errors.append(f"checkpoint directory does not exist: {root}")
        return errors

    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if FORBIDDEN_PATH_RE.search(rel):
            errors.append(f"forbidden file or directory inside checkpoint: {rel}")
        if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"} and p.stat().st_size < 2_000_000:
            if p.name.startswith("tokenizer"):
                continue
            txt = p.read_text(errors="ignore")
            m = FORBIDDEN_MANIFEST_RE.search(txt)
            if m:
                errors.append(f"forbidden provenance token {m.group(0)!r} in {rel}")
    return errors


def load_registry(config_path: str | Path | None = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "configs" / "checkpoints.json"
    return json.loads(Path(config_path).read_text())


def stage_release(registry_path: str | Path, src_root: str | Path, out_root: str | Path, dry_run: bool = False) -> dict:
    reg = load_registry(registry_path)
    src_base = Path(src_root)
    out_base = Path(out_root)
    staged, skipped = [], []

    for entry in reg.get("checkpoints", []):
        cid = entry["id"]
        fam = entry["family"]
        src = src_base / entry["local_subdir"]
        if not src.exists():
            skipped.append({"id": cid, "reason": f"not found at {src}"})
            continue
        errs = audit_checkpoint_dir(src, fam)
        if errs:
            raise ValueError(f"Policy audit failed for {cid}: {errs}")
        dst = out_base / fam / cid
        if not dry_run:
            if dst.exists():
                shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
        staged.append({"id": cid, "family": fam, "dst": str(dst)})
    return {"staged": staged, "skipped": skipped}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=None, help="Path to configs/checkpoints.json")
    ap.add_argument("--audit-dir", default=None, help="Audit a single checkpoint directory")
    ap.add_argument("--family", default="openwam_alpha", choices=list(ALLOWED_FAMILIES))
    ap.add_argument("--src-root", default=None, help="Root directory containing raw OpenWAM / Fast-WAM checkpoints")
    ap.add_argument("--out-root", default="./checkpoints/release", help="Clean staging output directory")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.audit_dir:
        errs = audit_checkpoint_dir(args.audit_dir, args.family)
        if errs:
            raise SystemExit("AUDIT FAILED:\n  - " + "\n  - ".join(errs))
        print(f"OK: {args.audit_dir} ({args.family}) passed release policy audit.")
        return

    if not args.src_root:
        reg = load_registry(args.registry)
        print(json.dumps(reg, indent=2))
        return

    res = stage_release(args.registry, args.src_root, args.out_root, dry_run=args.dry_run)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
