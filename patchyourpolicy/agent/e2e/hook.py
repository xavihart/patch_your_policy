"""Claude Code PreToolUse hook: allow only ONE plain `robot ...` command per Bash call (no pipes, chaining, loops, redirection,
scripts or other programs), so the agent controls the robot end to end, one command at a time.
Register it in the agent's settings.json as a PreToolUse hook for the Bash tool: `python -m patchyourpolicy.agent.e2e.hook`."""
import json
import re
import sys

ALLOWED = re.compile(r"\s*robot( (obs|done|wait|move|gripper)\b[^;&|<>`$()\n]*)?\s*")


def decide(payload: dict) -> dict | None:
    if payload.get("tool_name") != "Bash":
        return None
    if ALLOWED.fullmatch(payload.get("tool_input", {}).get("command", "")):
        return None
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
            "permissionDecisionReason": "Only one plain robot command per call is allowed (no pipes, &&, ;, loops, redirection "
                                        "or other programs). Look at the result before the next command."}}


if __name__ == "__main__":
    out = decide(json.load(sys.stdin))
    if out:
        print(json.dumps(out))
    sys.exit(0)
