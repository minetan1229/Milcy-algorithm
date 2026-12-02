#!/usr/bin/env python3
"""Single-command Fail-Fast verification gate for Milcy-algorithm.

Stage 1 (<1s):
  - .agents/run_checks.py static/policy guardrails (imports, placeholders, CI, physics, protected files)
  - Diff budget check on core production files under milcy/
  - Test-tampering check on tests/
  - ruff check on changed Python files

Stage 2 (seconds):
  - Smart pytest (-q -x) on changed-module unit tests + core regression tests
  - mypy on changed milcy/ Python files

End of output:
  - Compact human review summary listing touched files and AST-extracted functions.

Usage:
  python .agents/verify.py
  python .agents/verify.py --staged --check-branch
  python .agents/verify.py --stage1-only
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

CHECKS_DIR = Path(__file__).resolve().parent / "checks"
sys.path.insert(0, str(CHECKS_DIR))

from check_ci_and_branch import check_branch_name, check_ci_workflows
from check_diff_and_tests import (
    check_diff_budget,
    check_test_tampering,
    extract_changed_functions,
    parse_changed_lines_by_file,
    resolve_target_tests,
)
from check_imports import run_check as run_imports_check
from check_physics_traps import run_check as run_physics_check
from check_placeholders import run_check as run_placeholders_check
from check_protected_files import check_protected_paths
from common import get_current_branch, get_repo_root


def _run_git(args: list[str], repo_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _check_hooks_path(repo_root: Path) -> None:
    proc = _run_git(["config", "--get", "core.hooksPath"], repo_root)
    val = proc.stdout.strip()
    if val != ".agents/hooks":
        print(
            "[WARN] git core.hooksPath is not set to '.agents/hooks'. "
            "Run once: git config core.hooksPath .agents/hooks"
        )


def _collect_git_diff(repo_root: Path, *, staged: bool, base: str | None) -> tuple[dict[str, tuple[int, int]], str]:
    diff_args = ["diff"]
    if staged:
        diff_args.append("--cached")
    elif base:
        diff_args.append(base)
    else:
        diff_args.append("HEAD")

    numstat = _run_git([*diff_args, "--numstat"], repo_root)
    stats: dict[str, tuple[int, int]] = {}
    for line in numstat.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add_s, del_s, path = parts[0], parts[1], parts[2]
        added = int(add_s) if add_s.isdigit() else 0
        deleted = int(del_s) if del_s.isdigit() else 0
        stats[path] = (added, deleted)

    # Also include untracked files when inspecting working tree.
    if not staged and not base:
        untracked = _run_git(["ls-files", "--others", "--exclude-standard"], repo_root)
        for rel in untracked.stdout.splitlines():
            rel = rel.strip()
            if not rel:
                continue
            fpath = repo_root / rel
            if fpath.is_file():
                try:
                    line_count = len(fpath.read_text(encoding="utf-8", errors="replace").splitlines())
                except OSError:
                    line_count = 0
                stats.setdefault(rel, (line_count, 0))

    unified = _run_git([*diff_args, "-U0"], repo_root)
    return stats, unified.stdout


def _run_subprocess(cmd: list[str], repo_root: Path, label: str) -> bool:
    print(f"[RUN]  {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=repo_root, check=False)
    if proc.returncode != 0:
        print(f"[FAIL] {label} (exit={proc.returncode})")
        return False
    print(f"[OK]   {label}")
    return True


def _print_review_summary(repo_root: Path, stats: dict[str, tuple[int, int]], diff_text: str) -> None:
    print("\n=== Human Review Summary ===")
    if not stats:
        print("  (no modified files)")
        return
    changed_lines = parse_changed_lines_by_file(diff_text)
    for rel in sorted(stats):
        added, deleted = stats[rel]
        funcs = extract_changed_functions(repo_root / rel, changed_lines.get(rel, set()))
        func_note = f" -> {', '.join(funcs)}" if funcs else ""
        print(f"  {rel} (+{added}/-{deleted}){func_note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Fail-Fast verification gate for Milcy-algorithm.")
    parser.add_argument("--staged", action="store_true", help="Inspect only git staged changes.")
    parser.add_argument("--check-branch", action="store_true", help="Validate active git branch naming.")
    parser.add_argument("--stage1-only", action="store_true", help="Run only Stage 1 fast static/scope checks.")
    parser.add_argument("--skip-mypy", action="store_true", help="Skip mypy in Stage 2.")
    parser.add_argument("--with-regressions", action="store_true", help="Also run tests/test_audit_regressions.py in Stage 2.")
    parser.add_argument("--base", default=None, help="Compare against a specific git ref instead of HEAD.")
    args = parser.parse_args(argv)

    root = get_repo_root()
    _check_hooks_path(root)

    stats, diff_text = _collect_git_diff(root, staged=args.staged, base=args.base)
    changed_files = sorted(stats.keys())

    # Stage 1: fast static, policy, diff budget, and test-tampering checks
    checks: list[tuple[str, list[str]]] = [
        ("imports", run_imports_check(root)),
        ("placeholders", run_placeholders_check(root)),
        ("ci_workflows", check_ci_workflows(root)),
        ("physics_traps", run_physics_check(root)),
        ("protected_files", check_protected_paths(changed_files, root)),
        ("diff_budget", check_diff_budget(stats, root)),
        ("test_tampering", check_test_tampering(diff_text)),
    ]
    if args.check_branch:
        checks.append(("branch_policy", check_branch_name(get_current_branch(root), root)))

    stage1_failed = False
    for name, violations in checks:
        if violations:
            stage1_failed = True
            print(f"[FAIL] {name} ({len(violations)} violation(s))")
            for msg in violations:
                print(f"  - {msg}")
        else:
            print(f"[OK]   {name}")

    changed_py = [f for f in changed_files if f.endswith(".py") and (root / f).is_file()]
    if not stage1_failed and changed_py and shutil.which("ruff"):
        if not _run_subprocess(["ruff", "check", *changed_py], root, "ruff (changed)"):
            stage1_failed = True

    if stage1_failed:
        _print_review_summary(root, stats, diff_text)
        return 1

    if args.stage1_only:
        _print_review_summary(root, stats, diff_text)
        return 0

    # Stage 2: smart pytest + targeted mypy
    target_tests = resolve_target_tests(changed_files, root)
    if args.with_regressions and "tests/test_audit_regressions.py" not in target_tests:
        target_tests.append("tests/test_audit_regressions.py")
    if target_tests:
        if not _run_subprocess([sys.executable, "-m", "pytest", "-q", "-x", *target_tests], root, "pytest (smart)"):
            _print_review_summary(root, stats, diff_text)
            return 1

    changed_milcy_py = [f for f in changed_py if f.startswith("milcy/")]
    if not args.skip_mypy and changed_milcy_py and shutil.which("mypy"):
        if not _run_subprocess(["mypy", *changed_milcy_py], root, "mypy (changed)"):
            _print_review_summary(root, stats, diff_text)
            return 1

    _print_review_summary(root, stats, diff_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
