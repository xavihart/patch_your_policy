#!/bin/bash
# Run one end-to-end agent episode against a simulator that drives patchyourpolicy.agent.e2e.session.SessionBridge.
#   scripts/run_e2e_agent.sh <session_dir> "<goal sentence>" [budget]
# The agent may only call `robot ...` (one command per call), enforced by the PreToolUse hook below.
set -euo pipefail
SESSION=$1; GOAL=$2; BUDGET=${3:-110}
mkdir -p "$SESSION/.claude"
cat > "$SESSION/.claude/settings.json" <<JSON
{"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python -m patchyourpolicy.agent.e2e.hook"}]}]},
 "permissions": {"allow": ["Bash(robot:*)", "Read"]}}
JSON
PROMPT=$(python - "$GOAL" "$BUDGET" <<'PY'
import sys
from patchyourpolicy.agent.e2e.strict import AGENT_TASK_PROMPT
print(AGENT_TASK_PROMPT.format(goal=sys.argv[1], budget=sys.argv[2]))
PY
)
cd "$SESSION"
PYP_E2E_SESSION="$PWD" PATH="$(dirname "$(python -c 'import shutil;print(shutil.which("python"))')"):$PATH" \
  ${PYP_AGENT_CMD:-claude -p --model claude-opus-5-5} "$PROMPT"
