#!/usr/bin/env python3
"""Enforce GitHub Actions shell=bash invariant and branch naming policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get_current_branch, get_repo_root, load_policy


def check_ci_workflows(repo_root: Path | None = None, workflow_files: list[Path] | None = None) -> list[str]:
    """Verify all GitHub Actions workflows enforce defaults.run.shell == required_shell."""
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    ci_cfg = policy.get("ci_policy", {})
    required_shell = str(ci_cfg.get("required_shell", "bash"))

    if workflow_files is None:
        wf_dir = root / ci_cfg.get("workflows_dir", ".github/workflows")
        if not wf_dir.is_dir():
            return []
        workflow_files = sorted([*wf_dir.glob("*.yml"), *wf_dir.glob("*.yaml")])

    violations: list[str] = []
    for wf in workflow_files:
        with wf.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            violations.append(f"{wf}: workflow YAML is empty or invalid")
            continue

        default_shell = data.get("defaults", {}).get("run", {}).get("shell")
        if default_shell != required_shell:
            violations.append(
                f"{wf}: defaults.run.shell must be '{required_shell}' (found: {default_shell!r})"
            )

        jobs = data.get("jobs", {})
        if isinstance(jobs, dict):
            for job_name, job_cfg in jobs.items():
                if not isinstance(job_cfg, dict):
                    continue
                job_shell = job_cfg.get("defaults", {}).get("run", {}).get("shell")
                if job_shell is not None and job_shell != required_shell:
                    violations.append(
                        f"{wf}: job '{job_name}' defaults.run.shell must be '{required_shell}' (found: {job_shell!r})"
                    )
                for idx, step in enumerate(job_cfg.get("steps", []) or []):
                    if isinstance(step, dict) and "shell" in step and step["shell"] != required_shell:
                        step_name = step.get("name", f"step#{idx + 1}")
                        violations.append(
                            f"{wf}: job '{job_name}' step '{step_name}' shell must be '{required_shell}' "
                            f"(found: {step['shell']!r})"
                        )
    return violations


def check_branch_name(branch: str | None, repo_root: Path | None = None) -> list[str]:
    """Verify the active git branch is not protected and follows allowed prefixes."""
    if not branch:
        return []
    root = repo_root or get_repo_root()
    policy = load_policy(root)
    b_cfg = policy.get("branch_policy", {})
    protected = set(b_cfg.get("protected_branches", ["main", "master"]))
    prefixes = tuple(b_cfg.get("allowed_prefixes", ["mission/", "fix/", "feat/", "refactor/"]))

    if branch in protected:
        return [
            f"Direct work on protected branch '{branch}' is forbidden. "
            f"Create a branch starting with one of: {', '.join(prefixes)}"
        ]
    if prefixes and not branch.startswith(prefixes):
        return [
            f"Branch '{branch}' does not match allowed prefixes: {', '.join(prefixes)}"
        ]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check CI workflow shell invariant and git branch policy.")
    parser.add_argument("--check-branch", action="store_true", help="Also enforce active git branch naming.")
    parser.add_argument("--branch", default=None, help="Explicit branch name to validate (for testing).")
    args = parser.parse_args(argv)

    root = get_repo_root()
    violations = check_ci_workflows(root)
    if args.check_branch or args.branch is not None:
        branch = args.branch if args.branch is not None else get_current_branch(root)
        violations.extend(check_branch_name(branch, root))

    if violations:
        print("[FAILED] CI / Branch policy violation(s):", file=sys.stderr)
        for msg in violations:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
