#!/usr/bin/env python3
"""Diff budget, scope lock, test-tampering, AST changed-function summary, and smart test resolution."""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, load_policy, normalize_relpath

_SKIP_OR_XFAIL_RE = re.compile(
    r"^\+\s*(?:@pytest\.mark\.(?:skip|skipif|xfail)\b|pytest\.(?:skip|xfail)\s*\()"
)
_ASSERT_LINE_RE = re.compile(r"^([+-])\s*assert\b")
_TOLERANCE_RE = re.compile(r"\b(atol|rtol|abs|rel)\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")
_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def check_diff_budget(
    diff_stats: dict[str, tuple[int, int]],
    repo_root: Path | None = None,
    *,
    allow_large_diff: bool | None = None,
) -> list[str]:
    """Ensure core production edits stay within the configured file and line budgets."""
    if allow_large_diff is None:
        allow_large_diff = os.environ.get("MILCY_ALLOW_LARGE_DIFF") == "1"
    if allow_large_diff:
        return []

    root = repo_root or get_repo_root()
    policy = load_policy(root)
    cfg = policy.get("verify_policy", {})
    max_files = int(cfg.get("max_core_files", 2))
    max_lines = int(cfg.get("max_core_changed_lines", 80))
    core_roots = [str(r).rstrip("/") for r in cfg.get("core_roots", ["milcy"])]

    core_changes: dict[str, int] = {}
    for raw_path, (added, deleted) in diff_stats.items():
        rel = normalize_relpath(raw_path, root)
        if any(rel == r or rel.startswith(f"{r}/") for r in core_roots):
            core_changes[rel] = added + deleted

    violations: list[str] = []
    if len(core_changes) > max_files:
        listed = ", ".join(sorted(core_changes))
        violations.append(
            f"Core file diff budget exceeded: {len(core_changes)} file(s) changed "
            f"(limit {max_files}): {listed}. Keep edits focused or split the task."
        )

    total_lines = sum(core_changes.values())
    if total_lines > max_lines:
        violations.append(
            f"Core line diff budget exceeded: {total_lines} line(s) changed "
            f"(limit {max_lines}). Remove unrelated refactors or split the task."
        )
    return violations


def check_scope_compliance(
    changed_files: list[str],
    diff_stats: dict[str, tuple[int, int]],
    scope: dict[str, Any] | None,
    repo_root: Path | None = None,
) -> list[str]:
    """Verify production edits stay strictly within the active worktree's locked scope."""
    if not scope:
        return []

    root = repo_root or get_repo_root()
    policy = load_policy(root)
    cfg = policy.get("verify_policy", {})
    core_roots = [str(r).rstrip("/") for r in cfg.get("core_roots", ["milcy"])]

    allowed = {normalize_relpath(str(p), root) for p in scope.get("target_files", [])}
    violations: list[str] = []

    out_of_scope: list[str] = []
    scoped_lines = 0
    for raw_path in changed_files:
        rel = normalize_relpath(raw_path, root)
        is_core = any(rel == r or rel.startswith(f"{r}/") for r in core_roots)
        if not is_core:
            continue
        added, deleted = diff_stats.get(raw_path, (0, 0))
        scoped_lines += added + deleted
        if allowed and rel not in allowed:
            out_of_scope.append(rel)

    if out_of_scope:
        violations.append(
            f"Out-of-scope production edit(s): {', '.join(sorted(out_of_scope))} "
            f"(allowed: {', '.join(sorted(allowed))})."
        )

    max_lines = scope.get("max_lines")
    if isinstance(max_lines, int) and max_lines > 0 and scoped_lines > max_lines:
        violations.append(
            f"Scoped line budget exceeded: {scoped_lines} line(s) changed (scope limit {max_lines})."
        )
    return violations


def check_test_tampering(
    diff_text: str,
    *,
    allow_test_weakening: bool | None = None,
) -> list[str]:
    """Block test weakening such as deleting assertions, adding skips, or loosening tolerances."""
    if allow_test_weakening is None:
        allow_test_weakening = os.environ.get("MILCY_ALLOW_TEST_WEAKENING") == "1"
    if allow_test_weakening or not diff_text.strip():
        return []

    violations: list[str] = []
    current_file: str | None = None
    assert_counts: dict[str, list[int]] = {}  # file -> [added, removed]
    hunk_removed_tols: dict[str, float] = {}

    def _flush_hunk_tolerances() -> None:
        hunk_removed_tols.clear()

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            _flush_hunk_tolerances()
            path = line[len("+++ b/") :].strip()
            current_file = path if (path.startswith("tests/") and path.endswith(".py")) else None
            if current_file and current_file not in assert_counts:
                assert_counts[current_file] = [0, 0]
            continue

        if current_file is None:
            continue

        if line.startswith("@@ "):
            _flush_hunk_tolerances()
            continue

        if line.startswith("+++") or line.startswith("---"):
            continue

        if _SKIP_OR_XFAIL_RE.match(line):
            violations.append(
                f"{current_file}: newly added skip/xfail is blocked ({line[1:].strip()}). "
                "Fix the underlying failure instead of skipping tests."
            )

        assert_match = _ASSERT_LINE_RE.match(line)
        if assert_match:
            if assert_match.group(1) == "+":
                assert_counts[current_file][0] += 1
            else:
                assert_counts[current_file][1] += 1

        if line.startswith("-"):
            for key, raw_val in _TOLERANCE_RE.findall(line[1:]):
                val = float(raw_val)
                prev = hunk_removed_tols.get(key)
                hunk_removed_tols[key] = val if prev is None else min(prev, val)
        elif line.startswith("+"):
            for key, raw_val in _TOLERANCE_RE.findall(line[1:]):
                val = float(raw_val)
                prev = hunk_removed_tols.get(key)
                if prev is not None and val > prev * 1.0001:
                    violations.append(
                        f"{current_file}: loosened tolerance '{key}' from {prev:g} to {val:g}. "
                        "Keep existing test tolerances intact."
                    )

    for path, (added, removed) in sorted(assert_counts.items()):
        if removed > added:
            violations.append(
                f"{path}: net assertion count decreased (-{removed}/+{added}). "
                "Do not delete assertions to make tests pass."
            )

    return violations


def parse_changed_lines_by_file(diff_text: str) -> dict[str, set[int]]:
    """Parse unified diff text and return added/modified 1-based line numbers per file."""
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    new_line = 0

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[len("+++ b/") :].strip()
            changed.setdefault(current_file, set())
            continue
        if current_file is None:
            continue
        hunk = _HUNK_HEADER_RE.match(line)
        if hunk:
            new_line = int(hunk.group(1))
            continue
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            changed[current_file].add(new_line)
            new_line += 1
        elif line.startswith("-"):
            changed[current_file].add(max(1, new_line))
        elif line.startswith(" "):
            new_line += 1
    return changed


def extract_changed_functions(file_path: Path, changed_lines: set[int]) -> list[str]:
    """Return sorted enclosing function/method names touched by changed_lines in a Python file."""
    if not changed_lines or not file_path.is_file() or file_path.suffix != ".py":
        return []
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError):
        return []

    spans: list[tuple[int, int, str]] = []

    def _visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                cls_name = f"{prefix}{child.name}."
                _visit(child, cls_name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = getattr(child, "lineno", 0)
                end = getattr(child, "end_lineno", start)
                qual = f"{prefix}{child.name}"
                spans.append((start, end, qual))
                _visit(child, f"{qual}.")

    _visit(tree)

    touched: list[str] = []
    seen: set[str] = set()
    has_module_level = False

    for line_no in sorted(changed_lines):
        matching = [span for span in spans if span[0] <= line_no <= span[1]]
        if matching:
            _, _, name = min(matching, key=lambda s: s[1] - s[0])
            if name not in seen:
                seen.add(name)
                touched.append(name)
        else:
            has_module_level = True

    if has_module_level and "<module>" not in seen:
        touched.append("<module>")
    return touched


def resolve_target_tests(changed_files: list[str], repo_root: Path | None = None) -> list[str]:
    """Map changed files to fast unit tests plus core regression tests."""
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    cfg = policy.get("verify_policy", {})
    module_map: dict[str, list[str]] = cfg.get("module_test_map", {})
    always_run = [str(t) for t in cfg.get("always_run_tests", ["tests/test_audit_regressions.py"])]
    fallback = [
        str(t)
        for t in cfg.get("fallback_tests", ["tests/test_agent_guards.py", "tests/test_audit_regressions.py"])
    ]

    selected: list[str] = []

    def _add(test_path: str) -> None:
        if test_path not in selected and (root / test_path).is_file():
            selected.append(test_path)

    normalized = [normalize_relpath(p, root) for p in changed_files]
    matched_any = False

    for rel in normalized:
        if rel.startswith("tests/") and Path(rel).name.startswith("test_") and rel.endswith(".py"):
            _add(rel)
            matched_any = True
        for prefix, tests in module_map.items():
            if rel == prefix or (prefix.endswith("/") and rel.startswith(prefix)):
                for test_path in tests:
                    _add(str(test_path))
                matched_any = True

    if matched_any:
        for test_path in always_run:
            _add(test_path)
    else:
        for test_path in fallback:
            _add(test_path)

    return selected
