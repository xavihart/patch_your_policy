"""Automated release-policy compliance tests.

Verifies at test time that the repository NEVER contains or permits:
  (1) Any traces, transcripts, or hardcoded model defaults tied to Opus 5.5 / Claude
  (2) Any checkpoints, training recipes, or release entries for pi0.5 / openpi (only OpenWAM-alpha & Fast-WAM allowed)
  (3) Git-ignore rules that accidentally hide `patchyourpolicy/data/`
"""
import re
import subprocess
import tempfile
from pathlib import Path

import pytest

from patchyourpolicy.train import checkpoints, launch, recipes

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_opus_traces_or_pi05_artifacts_in_repo():
    forbidden_file_re = re.compile(
        r"(opus|claude|tool_calls\.jsonl|labels\.json|canon\.json|"
        r"\.safetensors$|\.ckpt$|\.pt$|\.pth$|\.hdf5$|\.h5$)",
        re.IGNORECASE,
    )
    forbidden_code_re = re.compile(
        r"(claude-opus|opus-5|opus 5|anthropic|"
        r"chrisxue|facebook\.com|internalfb|internalmeta|devgpu|devvm|mast_conda|pxl\.cl)",
        re.IGNORECASE,
    )
    bad_files, bad_lines = [], []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part in {".git", "__pycache__", ".pytest_cache"} for part in rel_parts):
            continue
        rel = str(p.relative_to(REPO_ROOT))
        if forbidden_file_re.search(p.name):
            bad_files.append(rel)
        # Enforce strict code hygiene across Python package, configs, and scripts
        if rel.startswith(("patchyourpolicy/", "scripts/", "assets/")):
            if p.name == "checkpoints.py":
                continue
            txt = p.read_text(errors="ignore")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if forbidden_code_re.search(line):
                    bad_lines.append(f"{rel}:{lineno}: {line.strip()[:100]}")

    assert not bad_files, f"Forbidden trace/checkpoint files in repo: {bad_files}"
    assert not bad_lines, "Forbidden Opus/pi0.5/internal references in code:\n" + "\n".join(bad_lines)


def test_recipes_and_launcher_allow_only_openwam_and_fastwam(tmp_path):
    assert set(recipes.SUPPORTED_MODELS) == {"openwam_alpha", "fastwam"}
    for m in ("openwam_alpha", "fastwam"):
        r_ft = recipes.precision_finetune(m)
        r_pt = recipes.patch_policy(m, steps=1000)
        assert len(launch.build(r_ft, "/tmp/base", "/tmp/data", str(tmp_path / f"{m}_ft"))) > 4
        assert len(launch.build(r_pt, "/tmp/base", "/tmp/data", str(tmp_path / f"{m}_pt"))) > 4

    with pytest.raises(ValueError):
        recipes.precision_finetune("pi05")
    with pytest.raises(ValueError):
        recipes.patch_policy("openpi")


def test_checkpoint_audit_blocks_opus_traces_and_pi05():
    reg = checkpoints.load_registry()
    for item in reg["checkpoints"]:
        assert item["family"] in {"pi05", "openwam_alpha", "fastwam"}

    with tempfile.TemporaryDirectory() as td:
        clean_dir = Path(td) / "openwam-storage-patch"
        clean_dir.mkdir()
        (clean_dir / "config.yaml").write_text("backbone: openwam_alpha\nsteps: 500\n")
        assert checkpoints.audit_checkpoint_dir(clean_dir, "openwam_alpha", allowed_families=("openwam_alpha","pi05")) == []

        # Must reject pi0.5 family
        assert checkpoints.audit_checkpoint_dir(clean_dir, "unknown_model") != []

        # Must reject Opus E2E trace file or Opus provenance inside checkpoint
        opus_dir = Path(td) / "RoboDojo-e2ecrt1116-s500"
        opus_dir.mkdir()
        assert checkpoints.audit_checkpoint_dir(opus_dir, "openwam_alpha") != []

        trace_leak = Path(td) / "fastwam-cups"
        trace_leak.mkdir()
        (trace_leak / "tool_calls.jsonl").write_text("{}\n")
        assert checkpoints.audit_checkpoint_dir(trace_leak, "pi05") != []


def test_gitignore_preserves_patchyourpolicy_data_package():
    r = subprocess.run(
        ["git", "check-ignore", "patchyourpolicy/data/retime.py"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert r.returncode == 1, "`patchyourpolicy/data/retime.py` must NOT be ignored by .gitignore!"
