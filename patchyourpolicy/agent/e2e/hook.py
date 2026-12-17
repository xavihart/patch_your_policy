"""Pre-tool-use guard for the step-by-step robot CLI evaluation harness.

Allows only ONE plain `robot ...` command per shell invocation (no pipes, chaining, loops, redirection,
scripts, or arbitrary programs), so an evaluated agent controls the robot strictly one command at a time.
"""
import json
import re
import sys

ALLOWED = re.compile(r"\s*robot( (obs|done|wait|move|gripper)\b[^;&|<>`$()\n]*)?\s*")


def decide(payload: dict) -> dict | None:
    if payload.get("tool_name") != "Bash":
        return None
    if ALLOWED.fullmatch(payload.get("tool_input", {}).get("command", "")):
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                "Only one plain robot command per call is allowed (no pipes, &&, ;, loops, redirection "
                "or other programs). Inspect the returned observation before issuing the next command."
            ),
        }
    }


if __name__ == "__main__":
    out = decide(json.load(sys.stdin))
    if out:
        print(json.dumps(out))
    sys.exit(0)
