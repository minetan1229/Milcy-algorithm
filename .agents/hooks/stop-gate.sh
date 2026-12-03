#!/usr/bin/env bash
# Drop-in Stop / TaskCompleted hook for AI coding agents (Claude Code, OpenCode, etc.).
# Runs .agents/verify.py in compact stop-hook mode:
#   - Exit 0 when working tree is clean or all checks pass.
#   - Exit 2 with compact failure details on stderr to block premature completion.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="python3"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

exec "$PYTHON_BIN" .agents/verify.py --stop-hook
