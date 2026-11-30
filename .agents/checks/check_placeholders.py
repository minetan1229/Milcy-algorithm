#!/usr/bin/env python3
"""Enforce Zero-Placeholder policy: block TODO/FIXME/XXX comments, stubs, and empty functions."""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, iter_python_files, load_policy


def _is_docstring_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_ellipsis_expr(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _decorator_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Attribute):
        return dec.attr
    if isinstance(dec, ast.Call):
        return _decorator_name(dec.func)
    return ""


def _is_abstract_or_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    allowed = {"abstractmethod", "overload"}
    return any(_decorator_name(dec) in allowed for dec in node.decorator_list)


def _is_protocol_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "Protocol":
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Protocol":
            return True
    return False


def _raises_not_implemented(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Raise) or stmt.exc is None:
        return False
    exc = stmt.exc
    if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
        return True
    if isinstance(exc, ast.Call):
        if isinstance(exc.func, ast.Name) and exc.func.id == "NotImplementedError":
            return True
        if isinstance(exc.func, ast.Attribute) and exc.func.attr == "NotImplementedError":
            return True
    return False


def check_file_placeholders(path: Path, markers: list[str]) -> list[str]:
    """Scan a Python file for placeholder comments and empty/stub function bodies."""
    source = path.read_text(encoding="utf-8")
    violations: list[str] = []

    if markers:
        marker_re = re.compile(r"\b(" + "|".join(re.escape(m) for m in markers) + r")\b")
        try:
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                if tok.type == tokenize.COMMENT:
                    match = marker_re.search(tok.string)
                    if match:
                        violations.append(
                            f"{path}:{tok.start[0]}: placeholder comment '{match.group(1)}' is forbidden"
                        )
        except tokenize.TokenError as exc:
            violations.append(f"{path}: tokenize error while scanning placeholders: {exc}")

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        violations.append(f"{path}:{exc.lineno}: SyntaxError while scanning placeholders: {exc.msg}")
        return violations

    protocol_methods: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _is_protocol_class(node):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    protocol_methods.add(id(child))

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if id(node) in protocol_methods or _is_abstract_or_overload(node):
            continue

        body = [stmt for stmt in node.body if not _is_docstring_expr(stmt)]
        if not body:
            violations.append(f"{path}:{node.lineno}: function '{node.name}' has an empty body")
            continue
        if len(body) == 1:
            stmt = body[0]
            if isinstance(stmt, ast.Pass):
                violations.append(f"{path}:{node.lineno}: stub function '{node.name}' contains only 'pass'")
            elif _is_ellipsis_expr(stmt):
                violations.append(f"{path}:{node.lineno}: stub function '{node.name}' contains only '...'")
            elif _raises_not_implemented(stmt):
                violations.append(
                    f"{path}:{node.lineno}: stub function '{node.name}' raises NotImplementedError"
                )
    return violations


def run_check(repo_root: Path | None = None, files: list[Path] | None = None) -> list[str]:
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    markers = list(policy.get("placeholder_markers", ["TODO", "FIXME", "XXX"]))
    targets = files if files is not None else iter_python_files(root, policy.get("placeholder_scan_roots", ["milcy"]))
    violations: list[str] = []
    for path in targets:
        violations.extend(check_file_placeholders(path, markers))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check for TODO/FIXME comments and stub/empty functions.")
    parser.add_argument("--files", nargs="*", default=None, help="Specific Python files to inspect.")
    args = parser.parse_args(argv)

    root = get_repo_root()
    files = [Path(f) for f in args.files] if args.files else None
    violations = run_check(root, files)
    if violations:
        print("[FAILED] Zero-Placeholder violation(s) detected:", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
