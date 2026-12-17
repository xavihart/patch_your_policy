#!/usr/bin/env bash
# Run one step-by-step agent evaluation episode against patchyourpolicy.agent.e2e.session.SessionBridge.
# Usage:
#   PYP_AGENT_CMD="<your-agent-cli>" scripts/run_e2e_agent.sh <session_dir> "<goal sentence>" [budget]
# Note: Rollout traces from proprietary third-party LLMs are for local evaluation only and must not be redistributed.
set -euo pipefail
SESSION="${1:?Usage: $0 <session_dir> <goal> [budget]}"
GOAL="${2:?Missing goal sentence}"
BUDGET="${3:-110}"
AGENT_CMD="${PYP_AGENT_CMD:?Set PYP_AGENT_CMD to your agent CLI command}"

mkdir -p "$SESSION"
PROMPT=$(python - "$GOAL" "$BUDGET" <<'PY'
import sys
from patchyourpolicy.agent.e2e.strict import AGENT_TASK_PROMPT
print(AGENT_TASK_PROMPT.format(goal=sys.argv[1], budget=sys.argv[2]))
PY
)
cd "$SESSION"
PYP_E2E_SESSION="$PWD" PATH="$(cd "$(dirname "$0")" && pwd):$(dirname "$(python -c 'import shutil;print(shutil.which("python"))')"):$PATH" \
  $AGENT_CMD "$PROMPT"
