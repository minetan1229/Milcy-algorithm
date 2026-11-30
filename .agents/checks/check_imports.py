#!/usr/bin/env python3
"""Block direct imports from separated air_simulation internal modules."""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, iter_python_files, load_policy


def check_file_imports(path: Path, forbidden_roots: set[str]) -> list[str]:
    """Inspect a Python file's AST for forbidden top-level imports."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{path}:{exc.lineno}: SyntaxError while scanning imports: {exc.msg}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in forbidden_roots:
                    violations.append(
                        f"{path}:{node.lineno}: forbidden direct import '{alias.name}'"
                    )
        elif isinstance(node, ast.ImportFrom):
            # Ignore relative imports (level > 0), which stay inside the local package.
            if node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top in forbidden_roots:
                    violations.append(
                        f"{path}:{node.lineno}: forbidden direct import from '{node.module}'"
                    )
    return violations


def run_check(repo_root: Path | None = None, files: list[Path] | None = None) -> list[str]:
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    forbidden = set(policy.get("forbidden_imports", []))
    targets = files if files is not None else iter_python_files(root, policy.get("import_scan_roots", ["milcy"]))
    violations: list[str] = []
    for path in targets:
        violations.extend(check_file_imports(path, forbidden))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check for forbidden air_simulation internal imports.")
    parser.add_argument("--files", nargs="*", default=None, help="Specific Python files to inspect.")
    args = parser.parse_args(argv)

    root = get_repo_root()
    files = [Path(f) for f in args.files] if args.files else None
    violations = run_check(root, files)
    if violations:
        print("[FAILED] Forbidden import(s) detected:", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
