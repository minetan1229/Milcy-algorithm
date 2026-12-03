"""Shared helpers for .agents guardrail scripts."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import yaml


def get_repo_root(start: Path | None = None) -> Path:
    """Resolve the repository root directory."""
    anchor = (start or Path(__file__)).resolve()
    for candidate in [anchor, *anchor.parents]:
        if (candidate / ".agents" / "policy.yaml").is_file():
            return candidate
        if (candidate / "pyproject.toml").is_file() and (candidate / "milcy").is_dir():
            return candidate
    return Path.cwd().resolve()


def load_policy(repo_root: Path | None = None) -> dict[str, Any]:
    """Load .agents/policy.yaml."""
    root = repo_root or get_repo_root()
    policy_path = root / ".agents" / "policy.yaml"
    with policy_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid policy format in {policy_path}")
    return data


def normalize_relpath(path_str: str, repo_root: Path) -> str:
    """Return a POSIX-style path relative to repo_root when possible."""
    raw = Path(path_str)
    try:
        resolved = raw.resolve() if raw.is_absolute() else (repo_root / raw).resolve()
        rel = resolved.relative_to(repo_root.resolve())
        return rel.as_posix()
    except ValueError:
        return Path(path_str).as_posix().lstrip("./")


def get_git_dir(repo_root: Path) -> Path:
    """Return the worktree-local git directory (isolated per worktree, never tracked)."""
    proc = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        raw = Path(proc.stdout.strip())
        return raw.resolve() if raw.is_absolute() else (repo_root / raw).resolve()
    return (repo_root / ".git").resolve()


def get_git_common_dir(repo_root: Path) -> Path:
    """Return the shared git common directory across all worktrees."""
    proc = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        raw = Path(proc.stdout.strip())
        return raw.resolve() if raw.is_absolute() else (repo_root / raw).resolve()
    return get_git_dir(repo_root)


def get_worktree_id(repo_root: Path) -> str:
    """Return a stable, filesystem-safe identifier for the active worktree."""
    resolved = repo_root.resolve()
    digest = hashlib.sha1(resolved.as_posix().encode("utf-8")).hexdigest()[:10]
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in resolved.name)[:32] or "wt"
    return f"{safe_name}-{digest}"


def list_active_worktree_paths(repo_root: Path) -> set[Path]:
    """Return resolved root paths of all registered git worktrees."""
    proc = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return {repo_root.resolve()}
    paths: set[Path] = set()
    for line in proc.stdout.splitlines():
        if line.startswith("worktree "):
            wt_path = Path(line[len("worktree ") :].strip())
            if wt_path.exists():
                paths.add(wt_path.resolve())
    return paths or {repo_root.resolve()}


def get_staged_files(repo_root: Path) -> list[str]:
    """Return POSIX relative paths of staged files in git."""
    proc = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMRD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def get_current_branch(repo_root: Path) -> str | None:
    """Return the current git branch name, or None if detached HEAD."""
    proc = subprocess.run(
        ["git", "symbolic-ref", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return None
    branch = proc.stdout.strip()
    return branch or None


def iter_python_files(repo_root: Path, roots: list[str]) -> list[Path]:
    """Collect sorted .py files under the configured root directories."""
    files: list[Path] = []
    for rel_root in roots:
        base = repo_root / rel_root
        if base.is_file() and base.suffix == ".py":
            files.append(base)
        elif base.is_dir():
            files.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
    return files
