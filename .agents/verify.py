#!/usr/bin/env python3
"""Single-command Fail-Fast verification gate for Milcy-algorithm.

Stage 1 (<1s):
  - Static/policy guardrails (imports, placeholders, CI, physics, protected files)
  - Worktree-local scope lock & cross-worktree file lease conflict check
  - Diff budget check on core production files under milcy/
  - Test-tampering check on tests/
  - ruff check on changed Python files

Stage 2 (seconds):
  - Smart pytest (-q -x --tb=short, isolated --basetemp per worktree)
  - mypy on changed milcy/ Python files

Modes:
  python .agents/verify.py                      # Standard full output
  python .agents/verify.py --compact            # Token-efficient compact output for agents
  python .agents/verify.py --stop-hook          # Stop/TaskCompleted hook mode (exit 2 + compact stderr on fail)
  python .agents/verify.py --staged --check-branch
  python .agents/verify.py --stage1-only
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

AGENTS_DIR = Path(__file__).resolve().parent
CHECKS_DIR = AGENTS_DIR / "checks"
sys.path.insert(0, str(AGENTS_DIR))
sys.path.insert(0, str(CHECKS_DIR))

from check_ci_and_branch import check_branch_name, check_ci_workflows
from check_diff_and_tests import (
    check_diff_budget,
    check_scope_compliance,
    check_test_tampering,
    extract_changed_functions,
    parse_changed_lines_by_file,
    resolve_target_tests,
)
from check_imports import run_check as run_imports_check
from check_physics_traps import run_check as run_physics_check
from check_placeholders import run_check as run_placeholders_check
from check_protected_files import check_protected_paths
from common import get_current_branch, get_git_dir, get_repo_root
from scope_manager import find_lease_conflicts, load_scope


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


def _check_hooks_path(repo_root: Path, *, compact: bool) -> None:
    if compact:
        return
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


def _tail_lines(text: str, max_lines: int = 25) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return "\n".join(lines)
    omitted = len(lines) - max_lines
    return f"... ({omitted} earlier line(s) omitted)\n" + "\n".join(lines[-max_lines:])


def _run_subprocess(
    cmd: list[str],
    repo_root: Path,
    label: str,
    *,
    compact: bool,
    err_stream: object,
) -> bool:
    if not compact:
        print(f"[RUN]  {label}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=repo_root, check=False)
        if proc.returncode != 0:
            print(f"[FAIL] {label} (exit={proc.returncode})")
            return False
        print(f"[OK]   {label}")
        return True

    proc = subprocess.run(
        cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p and p.strip())
        print(f"[FAIL] {label} (exit={proc.returncode})", file=err_stream)  # type: ignore[arg-type]
        if combined:
            print(_tail_lines(combined, max_lines=25), file=err_stream)  # type: ignore[arg-type]
        return False
    return True


def _print_review_summary(
    repo_root: Path,
    stats: dict[str, tuple[int, int]],
    diff_text: str,
    *,
    compact: bool = False,
) -> None:
    if compact:
        total_add = sum(a for a, _ in stats.values())
        total_del = sum(d for _, d in stats.values())
        print(f"[PASS] verify ok ({len(stats)} file(s), +{total_add}/-{total_del})")
        if not stats:
            return
    else:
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
    parser.add_argument("--with-regressions", action="store_true", help="Also run tests/test_audit_regressions.py.")
    parser.add_argument("--no-scope", action="store_true", help="Skip worktree scope and lease checks.")
    parser.add_argument("--compact", action="store_true", help="Emit token-efficient compact output.")
    parser.add_argument(
        "--stop-hook",
        action="store_true",
        help="Agent Stop/TaskCompleted hook mode: exit 0 on clean tree or pass, exit 2 with compact stderr on failure.",
    )
    parser.add_argument("--base", default=None, help="Compare against a specific git ref instead of HEAD.")
    args = parser.parse_args(argv)

    compact = bool(args.compact or args.stop_hook)
    fail_code = 2 if args.stop_hook else 1
    err_stream = sys.stderr if args.stop_hook else sys.stdout

    root = get_repo_root()
    _check_hooks_path(root, compact=compact)

    stats, diff_text = _collect_git_diff(root, staged=args.staged, base=args.base)
    changed_files = sorted(stats.keys())

    # In stop-hook mode, do not block read-only or no-change turns.
    if args.stop_hook and not changed_files:
        return 0

    scope = None if args.no_scope else load_scope(root)
    lease_conflicts = find_lease_conflicts(changed_files, root) if not args.no_scope else []

    # Stage 1: fast static, policy, scope, lease, diff budget, and test-tampering checks
    checks: list[tuple[str, list[str]]] = [
        ("imports", run_imports_check(root)),
        ("placeholders", run_placeholders_check(root)),
        ("ci_workflows", check_ci_workflows(root)),
        ("physics_traps", run_physics_check(root)),
        ("protected_files", check_protected_paths(changed_files, root)),
        ("scope_lock", check_scope_compliance(changed_files, stats, scope, root)),
        ("worktree_leases", lease_conflicts),
        ("diff_budget", check_diff_budget(stats, root)),
        ("test_tampering", check_test_tampering(diff_text)),
    ]
    if args.check_branch:
        checks.append(("branch_policy", check_branch_name(get_current_branch(root), root)))

    stage1_failed = False
    for name, violations in checks:
        if violations:
            stage1_failed = True
            print(f"[FAIL] {name} ({len(violations)} violation(s))", file=err_stream)
            for msg in violations:
                print(f"  - {msg}", file=err_stream)
        elif not compact:
            print(f"[OK]   {name}")

    changed_py = [f for f in changed_files if f.endswith(".py") and (root / f).is_file()]
    if not stage1_failed and changed_py and shutil.which("ruff"):
        if not _run_subprocess(["ruff", "check", *changed_py], root, "ruff (changed)", compact=compact, err_stream=err_stream):
            stage1_failed = True

    if stage1_failed:
        if not compact:
            _print_review_summary(root, stats, diff_text, compact=False)
        return fail_code

    if args.stage1_only:
        _print_review_summary(root, stats, diff_text, compact=compact)
        return 0

    # Stage 2: smart pytest (worktree-isolated basetemp) + targeted mypy
    target_tests = resolve_target_tests(changed_files, root)
    if args.with_regressions and "tests/test_audit_regressions.py" not in target_tests:
        target_tests.append("tests/test_audit_regressions.py")
    if target_tests:
        basetemp = get_git_dir(root) / "pytest-tmp"
        pytest_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "--tb=short",
            "--no-header",
            f"--basetemp={basetemp.as_posix()}",
            *target_tests,
        ]
        if not _run_subprocess(pytest_cmd, root, "pytest (smart)", compact=compact, err_stream=err_stream):
            if not compact:
                _print_review_summary(root, stats, diff_text, compact=False)
            return fail_code

    changed_milcy_py = [f for f in changed_py if f.startswith("milcy/")]
    if not args.skip_mypy and changed_milcy_py and shutil.which("mypy"):
        if not _run_subprocess(["mypy", *changed_milcy_py], root, "mypy (changed)", compact=compact, err_stream=err_stream):
            if not compact:
                _print_review_summary(root, stats, diff_text, compact=False)
            return fail_code

    _print_review_summary(root, stats, diff_text, compact=compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
