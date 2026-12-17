"""Provider-agnostic CLI adapter for offline failure-mode discovery.

Configure `PYP_LLM_CMD` to any local or API-backed VLM/LLM CLI that accepts a prompt as its final argument
and prints the completion to stdout, for example:
    export PYP_LLM_CMD="llm -m gpt-4o"
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess


def llm(prompt: str, timeout: int = 900, cwd: str | None = None) -> str:
    raw_cmd = os.environ.get("PYP_LLM_CMD", "").strip()
    if not raw_cmd:
        raise RuntimeError(
            "PYP_LLM_CMD is not set. Configure PYP_LLM_CMD to your preferred VLM/LLM CLI "
            "(the prompt string is appended as the final argument)."
        )
    cmd = shlex.split(raw_cmd) + [prompt]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd or os.getcwd())
    if r.returncode != 0:
        raise RuntimeError(f"LLM command failed ({r.returncode}): {r.stderr[-500:]}")
    return r.stdout


def last_json(text: str) -> dict:
    """Parse the last JSON object in a model answer (models sometimes add prose around it)."""
    for m in reversed(list(re.finditer(r"\{.*\}", text, re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    raise ValueError("no JSON object in LLM answer")
