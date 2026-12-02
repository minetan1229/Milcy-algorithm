#!/usr/bin/env python3
"""Block unauthorized edits to protected or single-source-of-truth files.

Usage:
  python .agents/checks/check_protected_files.py --staged
  python .agents/checks/check_protected_files.py --files AGENTS.md milcy/interfaces.py
  echo '{"tool_input": {"file_path": "AGENTS.md"}}' | python .agents/checks/check_protected_files.py

Environment overrides:
  MILCY_ALLOW_PROTECTED_EDIT=1  Allow edits to hard_block files.
  MILCY_ALLOW_GUARDED_EDIT=1    Allow edits to guarded files without test updates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, get_staged_files, load_policy, normalize_relpath


def check_protected_paths(
    paths: list[str],
    repo_root: Path | None = None,
    *,
    allow_protected: bool | None = None,
    allow_guarded: bool | None = None,
) -> list[str]:
    """Check whether any target paths violate protected file rules."""
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    cfg = policy.get("protected_files", {})
    hard_block = set(cfg.get("hard_block", []))
    guarded = set(cfg.get("guarded", []))

    if allow_protected is None:
        allow_protected = os.environ.get("MILCY_ALLOW_PROTECTED_EDIT") == "1"
    if allow_guarded is None:
        allow_guarded = os.environ.get("MILCY_ALLOW_GUARDED_EDIT") == "1"

    normalized = [normalize_relpath(p, root) for p in paths]
    has_test_update = any(p.startswith("tests/") and p.endswith(".py") for p in normalized)

    violations: list[str] = []
    for rel in normalized:
        if rel in hard_block and not allow_protected:
            violations.append(
                f"Hard-blocked file '{rel}' cannot be modified without MILCY_ALLOW_PROTECTED_EDIT=1."
            )
        elif rel in guarded and not allow_guarded and not has_test_update:
            violations.append(
                f"Guarded SSOT/CI file '{rel}' requires accompanying tests/ update or MILCY_ALLOW_GUARDED_EDIT=1."
            )
    return violations


def _extract_paths_from_stdin() -> list[str]:
    if sys.stdin.isatty():
        return []
    raw = sys.stdin.read().strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return [line.strip() for line in raw.splitlines() if line.strip()]
    if isinstance(payload, dict):
        paths: list[str] = []
        tool_input = payload.get("tool_input")
        containers = [payload]
        if isinstance(tool_input, dict):
            containers.append(tool_input)
        for container in containers:
            for key in ("file_path", "path", "target_file", "TargetFile"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    paths.append(val.strip())
        return paths
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check edits against protected file policy.")
    parser.add_argument("--staged", action="store_true", help="Inspect git staged files.")
    parser.add_argument("--files", nargs="*", default=[], help="Explicit file paths to inspect.")
    args = parser.parse_args(argv)

    root = get_repo_root()
    targets: list[str] = list(args.files)
    if args.staged:
        targets.extend(get_staged_files(root))
    if not targets:
        targets = _extract_paths_from_stdin()
    if not targets:
        return 0

    violations = check_protected_paths(targets, root)
    if violations:
        print("[BLOCKED] Protected file policy violation:", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
