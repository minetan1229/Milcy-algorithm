#!/usr/bin/env python3
"""Static AST guardrails for critical physics & anti-cheat invariants in AGENTS.md.

Checks:
  1. flight_6dof.py:
     - Defines `euler_rates_from_body_omega` (no raw [p, r, q] Euler rate shortcut).
     - Never passes abs(vx)/np.abs(vx)/xp.abs(vx)/math.fabs(vx) as 2nd arg of atan2/arctan2.
     - Keeps default `dt` parameter <= max_dt_seconds (0.002s).
  2. benchmark.py:
     - Every `evaluate_mesh(...)` call passes `elevon_deg=0.0` (prevents elevon double-counting).
     - Uses `.deterministic_score` (anti-cheat scoring contract).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_repo_root, load_policy


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _is_abs_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return _call_name(node) in {"abs", "fabs"}


def _contains_abs_call(node: ast.AST) -> bool:
    return any(_is_abs_call(child) for child in ast.walk(node))


def check_flight_6dof_file(path: Path, max_dt: float = 0.002) -> list[str]:
    """Check static physics invariants in milcy/aero/flight_6dof.py."""
    if not path.is_file():
        return [f"{path}: required file not found"]

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []

    has_euler_helper = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == "euler_rates_from_body_omega":
                has_euler_helper = True
            # Check default dt parameter values
            args = node.args.args
            defaults = node.args.defaults
            if defaults:
                for arg, default in zip(args[-len(defaults) :], defaults):
                    if arg.arg == "dt" and isinstance(default, ast.Constant) and isinstance(default.value, (int, float)):
                        if float(default.value) > max_dt + 1e-12:
                            violations.append(
                                f"{path}:{node.lineno}: default dt={default.value} exceeds max_dt={max_dt}"
                            )

        if isinstance(node, ast.Call) and _call_name(node) in {"atan2", "arctan2"}:
            if len(node.args) >= 2 and _contains_abs_call(node.args[1]):
                violations.append(
                    f"{path}:{node.lineno}: atan2/arctan2 2nd argument must preserve vx sign (abs(vx) is forbidden)"
                )

    if not has_euler_helper:
        violations.append(
            f"{path}: missing required 'euler_rates_from_body_omega' helper (direct [p, r, q] mapping is forbidden)"
        )
    return violations


def check_benchmark_file(path: Path) -> list[str]:
    """Check static VLM double-counting and anti-cheat invariants in milcy/aero/benchmark.py."""
    if not path.is_file():
        return [f"{path}: required file not found"]

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    violations: list[str] = []

    found_evaluate_mesh = False
    found_deterministic_score = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "deterministic_score":
            found_deterministic_score = True

        if isinstance(node, ast.Call) and _call_name(node) == "evaluate_mesh":
            found_evaluate_mesh = True
            elevon_kw = next((kw for kw in node.keywords if kw.arg == "elevon_deg"), None)
            if elevon_kw is None:
                violations.append(
                    f"{path}:{node.lineno}: evaluate_mesh() must explicitly pass elevon_deg=0.0 to prevent double-counting"
                )
            elif not (
                isinstance(elevon_kw.value, ast.Constant)
                and isinstance(elevon_kw.value.value, (int, float))
                and float(elevon_kw.value.value) == 0.0
            ):
                violations.append(
                    f"{path}:{node.lineno}: evaluate_mesh() must pass literal elevon_deg=0.0 (elevon is already folded in 3D mesh)"
                )

    if not found_evaluate_mesh:
        violations.append(f"{path}: expected at least one vlm.evaluate_mesh() call")
    if not found_deterministic_score:
        violations.append(f"{path}: must use EvaluationMetric.deterministic_score for anti-cheat scoring")
    return violations


def run_check(repo_root: Path | None = None) -> list[str]:
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    inv = policy.get("physics_invariants", {})
    flight_path = root / inv.get("flight_6dof_path", "milcy/aero/flight_6dof.py")
    bench_path = root / inv.get("benchmark_path", "milcy/aero/benchmark.py")
    max_dt = float(inv.get("max_dt_seconds", 0.002))

    violations: list[str] = []
    violations.extend(check_flight_6dof_file(flight_path, max_dt=max_dt))
    violations.extend(check_benchmark_file(bench_path))
    return violations


def main() -> int:
    violations = run_check(get_repo_root())
    if violations:
        print("[FAILED] Physics / anti-cheat invariant violation(s):", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
