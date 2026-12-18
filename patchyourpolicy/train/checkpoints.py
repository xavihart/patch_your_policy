# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Checkpoint registry, Hugging Face Hub downloader/uploader, and OSS release audit.

Provides:
  - `pyp-stage-ckpts --list`: list all task x model x role (`base`, `precision_ft`, `patch`) checkpoints.
  - `pyp-stage-ckpts --download --out ./checkpoints [--model pi05] [--task storage]`: download released checkpoints
    from Hugging Face Hub (`PYP_HF_REPO`, default `facebook/patch-your-policy`).
  - `pyp-stage-ckpts --upload-hf --src /path/to/staged_ckpts --repo-id <org/repo>`: upload audited checkpoints to HF Hub.
  - `pyp-stage-ckpts --audit-dir /path/to/ckpt --family pi05`: audit a checkpoint directory prior to public release.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

DEFAULT_HF_REPO = "xavihart/patch-your-policy"
ALLOWED_RELEASE_FAMILIES = ("pi05", "openwam_alpha", "fastwam")

FORBIDDEN_PATH_RE = re.compile(
    r"(opus|claude|anthropic|e2ecraw|e2ecrt|e2ek25|opusrec|"
    r"tool_calls\.jsonl|labels\.json|canon\.json)",
    re.IGNORECASE,
)

FORBIDDEN_MANIFEST_RE = re.compile(
    r"(claude|opus|anthropic|e2e_agent)",
    re.IGNORECASE,
)


def audit_checkpoint_dir(
    ckpt_dir: str | Path,
    family: str = "pi05",
    allowed_families: tuple[str, ...] = ("pi05",),
) -> list[str]:
    """Return policy violations found in `ckpt_dir` (empty list == clean).
    By default (`allowed_families=('pi05',)`), enforces the L1721015RCRO public weight scope (`pi05` only).
    Pass `allowed_families=ALLOWED_RELEASE_FAMILIES` when auditing OpenWAM/Fast-WAM checkpoints after RCR amendment.
    """
    errors: list[str] = []
    if family not in allowed_families:
        errors.append(f"disallowed checkpoint release family {family!r}; allowed={allowed_families}")

    root = Path(ckpt_dir)
    if FORBIDDEN_PATH_RE.search(str(root.name)):
        errors.append(f"forbidden token in checkpoint directory name: {root.name}")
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


def filter_entries(
    reg: dict,
    model: str | None = None,
    task: str | None = None,
    role: str | None = None,
    public_only: bool = True,
) -> list[dict]:
    out = []
    for item in reg.get("checkpoints", []):
        if public_only and not item.get("public_release", True):
            continue
        if model and item["family"] != model:
            continue
        if task and item["task"] != task:
            continue
        if role and item["role"] != role:
            continue
        out.append(item)
    return out


def download_from_hf(
    entries: list[dict],
    out_dir: str | Path,
    repo_id: str,
) -> list[Path]:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: `pip install huggingface_hub`") from exc

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for it in entries:
        sub = it["subpath"]
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=[f"{sub}/**", f"{sub}/*"],
            local_dir=str(out_root),
        )
        downloaded.append(out_root / sub)
    return downloaded


def upload_to_hf(
    entries: list[dict],
    src_root: str | Path,
    repo_id: str,
    allowed_families: tuple[str, ...] = ("pi05",),
) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: `pip install huggingface_hub`") from exc

    src = Path(src_root)
    for it in entries:
        sub = it["subpath"]
        folder = (src / sub).resolve()
        errs = audit_checkpoint_dir(folder, it["family"], allowed_families=allowed_families)
        if errs:
            raise SystemExit(f"AUDIT FAILED on {sub} ({folder}):\n  - " + "\n  - ".join(errs))

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    for it in entries:
        sub = it["subpath"]
        folder = (src / sub).resolve()
        print(f"Uploading {sub} <- {folder} to {repo_id} ...")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(folder),
            path_in_repo=sub,
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=None, help="Path to configs/checkpoints.json")
    ap.add_argument("--list", action="store_true", help="Print checkpoint table")
    ap.add_argument("--include-external", action="store_true", help="Include checkpoints requiring external/amended release")
    ap.add_argument("--model", default=None, choices=list(ALLOWED_RELEASE_FAMILIES))
    ap.add_argument("--task", default=None)
    ap.add_argument("--role", default=None, choices=["base", "precision_ft", "patch"])
    ap.add_argument("--download", action="store_true", help="Download matching checkpoints from Hugging Face Hub")
    ap.add_argument("--out", default="./checkpoints", help="Local destination directory for --download")
    ap.add_argument("--upload-hf", action="store_true", help="Audit and upload staged checkpoints to Hugging Face Hub")
    ap.add_argument("--src", default=None, help="Local staged checkpoints root for --upload-hf")
    ap.add_argument("--repo-id", default=os.environ.get("PYP_HF_REPO", DEFAULT_HF_REPO), help="Hugging Face repo id")
    ap.add_argument("--audit-dir", default=None, help="Audit a single checkpoint directory")
    ap.add_argument("--family", default="pi05", choices=list(ALLOWED_RELEASE_FAMILIES))
    args = ap.parse_args(argv)

    if args.audit_dir:
        allowed = ALLOWED_RELEASE_FAMILIES if args.include_external else ("pi05",)
        errs = audit_checkpoint_dir(args.audit_dir, args.family, allowed_families=allowed)
        if errs:
            raise SystemExit("AUDIT FAILED:\n  - " + "\n  - ".join(errs))
        print(f"OK: {args.audit_dir} ({args.family}) passed OSS release audit.")
        return

    reg = load_registry(args.registry)
    entries = filter_entries(
        reg,
        model=args.model,
        task=args.task,
        role=args.role,
        public_only=not args.include_external,
    )

    if args.download:
        paths = download_from_hf(entries, args.out, args.repo_id)
        for p in paths:
            print(f"Downloaded: {p}")
        return

    if args.upload_hf:
        if not args.src:
            raise SystemExit("--upload-hf requires --src /path/to/patch_your_policy_checkpoints")
        allowed = ALLOWED_RELEASE_FAMILIES if args.include_external else ("pi05",)
        upload_to_hf(entries, args.src, args.repo_id, allowed_families=allowed)
        return

    for it in entries:
        rel_tag = "public" if it.get("public_release", True) else "train-locally / RCR-amend"
        print(f"{it['id']:32s}  {it['family']:13s}  {it['task']:10s}  {it['role']:12s}  {it['subpath']:34s}  [{rel_tag}]")


if __name__ == "__main__":
    main()
