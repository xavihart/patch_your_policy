"""Minimal, provider-agnostic LLM call through a command-line agent.

The command is configurable so that any CLI that takes a prompt and prints the answer works. Default: Claude Code.
    PYP_LLM_CMD="claude -p --allowedTools Read --model claude-opus-5-5"   (prompt appended as the last argument)
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess

DEFAULT_CMD = "claude -p --allowedTools Read --model claude-opus-5-5"


def llm(prompt: str, timeout: int = 900, cwd: str | None = None) -> str:
    cmd = shlex.split(os.environ.get("PYP_LLM_CMD", DEFAULT_CMD)) + [prompt]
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
