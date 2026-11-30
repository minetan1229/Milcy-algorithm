#!/usr/bin/env python3
"""Run all mechanical agent guardrail checks for Milcy-algorithm.

Usage:
  python .agents/run_checks.py
  python .agents/run_checks.py --staged --check-branch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CHECKS_DIR = Path(__file__).resolve().parent / "checks"
sys.path.insert(0, str(CHECKS_DIR))

from check_ci_and_branch import check_branch_name, check_ci_workflows
from check_imports import run_check as run_imports_check
from check_physics_traps import run_check as run_physics_check
from check_placeholders import run_check as run_placeholders_check
from check_protected_files import check_protected_paths
from common import get_current_branch, get_repo_root, get_staged_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Milcy-algorithm agent guardrail checks.")
    parser.add_argument("--staged", action="store_true", help="Validate git staged files against protected_files.")
    parser.add_argument("--check-branch", action="store_true", help="Validate active git branch naming.")
    args = parser.parse_args(argv)

    root = get_repo_root()
    checks: list[tuple[str, list[str]]] = [
        ("imports", run_imports_check(root)),
        ("placeholders", run_placeholders_check(root)),
        ("ci_workflows", check_ci_workflows(root)),
        ("physics_traps", run_physics_check(root)),
    ]

    if args.staged:
        staged = get_staged_files(root)
        checks.append(("protected_files", check_protected_paths(staged, root)))

    if args.check_branch:
        checks.append(("branch_policy", check_branch_name(get_current_branch(root), root)))

    failed = False
    for name, violations in checks:
        if violations:
            failed = True
            print(f"[FAIL] {name} ({len(violations)} violation(s))")
            for msg in violations:
                print(f"  - {msg}")
        else:
            print(f"[OK]   {name}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
