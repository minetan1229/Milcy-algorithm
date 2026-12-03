"""Shared helpers for .agents guardrail scripts."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-untyped]
except ModuleNotFoundError:
    yaml = None

_FALLBACK_POLICY: dict[str, Any] = {
    "protected_files": {
        "hard_block": ["AGENTS.md", ".agents/policy.yaml"],
        "guarded": [
            "milcy/interfaces.py",
            "config/milcy_map_elites.yaml",
            "config/cfd_calibration.json",
            ".github/workflows/ci.yml",
        ],
    },
    "verify_policy": {
        "max_core_files": 2,
        "max_core_changed_lines": 80,
        "core_roots": ["milcy"],
        "always_run_tests": ["tests/test_agent_guards.py"],
        "fallback_tests": ["tests/test_agent_guards.py"],
        "module_test_map": {},
    },
    "forbidden_commands": [
        {
            "pattern": r"(^|[;&|]\s*)rm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|--recursive\s+--force)\s+(/|~|\.\s*$|\.$|\*)",
            "reason": "Recursive forced deletion of root, home, or workspace root is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)git\s+push\b[^\n]*(\s--force\b|\s-f\b)",
            "reason": "Force-pushing git history is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)git\s+push\b[^\n]*\s(main|master)(\s|$)",
            "reason": "Direct push to main/master is forbidden; use a mission/* or fix/* branch.",
        },
        {
            "pattern": r"(^|[;&|]\s*)git\s+reset\s+--hard\b",
            "reason": "Destructive git reset --hard is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)git\s+clean\s+-[a-zA-Z]*f",
            "reason": "Destructive git clean -f is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)git\s+(checkout\s+--\s+\.|restore\s+\.)(\s|$)",
            "reason": "Bulk discard of working tree changes is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)chmod\s+(-R\s+)?777\b",
            "reason": "Setting world-writable 777 permissions is forbidden.",
        },
        {
            "pattern": r"(curl|wget)\b[^\n]*\|\s*(ba)?sh\b",
            "reason": "Piping remote scripts directly into a shell is forbidden.",
        },
        {
            "pattern": r"(^|[;&|]\s*)(mkfs(\.[a-z0-9]+)?|dd\s+if=)",
            "reason": "Low-level disk/device write commands are forbidden.",
        },
    ],
    "forbidden_imports": ["air_simulation", "physics", "core", "geometry", "optimization"],
    "import_scan_roots": ["milcy", "tools", "tests"],
    "placeholder_scan_roots": ["milcy"],
    "placeholder_markers": ["TODO", "FIXME", "XXX"],
    "branch_policy": {
        "protected_branches": ["main", "master"],
        "allowed_prefixes": ["mission/", "fix/", "feat/", "refactor/"],
    },
    "ci_policy": {"workflows_dir": ".github/workflows", "required_shell": "bash"},
    "physics_invariants": {
        "flight_6dof_path": "milcy/aero/flight_6dof.py",
        "benchmark_path": "milcy/aero/benchmark.py",
        "max_dt_seconds": 0.002,
    },
}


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
    """Load .agents/policy.yaml, falling back safely if PyYAML is unavailable in system Python."""
    root = repo_root or get_repo_root()
    policy_path = root / ".agents" / "policy.yaml"
    if yaml is None:
        return dict(_FALLBACK_POLICY)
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
