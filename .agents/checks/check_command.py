#!/usr/bin/env python3
"""Block dangerous shell commands before execution.

Supports both CLI arguments and PreToolUse JSON payloads on stdin:
  python .agents/checks/check_command.py "git push --force origin main"
  echo '{"tool_input": {"command": "rm -rf /"}}' | python .agents/checks/check_command.py

Exit codes:
  0: Allowed
  2: Blocked by policy
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, load_policy


def check_command_string(command: str, repo_root: Path | None = None) -> list[str]:
    """Return violation messages for a command string."""
    policy = load_policy(repo_root)
    violations: list[str] = []
    for rule in policy.get("forbidden_commands", []):
        pattern = rule["pattern"]
        reason = rule.get("reason", "Forbidden command pattern matched.")
        if re.search(pattern, command):
            violations.append(f"{reason} (matched: {pattern})")
    return violations


def _extract_command_from_stdin() -> str | None:
    if sys.stdin.isatty():
        return None
    raw = sys.stdin.read().strip()
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(payload, dict):
        if isinstance(payload.get("command"), str):
            return payload["command"]
        tool_input = payload.get("tool_input")
        if isinstance(tool_input, dict) and isinstance(tool_input.get("command"), str):
            return tool_input["command"]
    return None


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    command = " ".join(args).strip() if args else (_extract_command_from_stdin() or "")
    if not command:
        return 0

    violations = check_command_string(command, get_repo_root())
    if violations:
        print(f"[BLOCKED] Dangerous command rejected: {command}", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
