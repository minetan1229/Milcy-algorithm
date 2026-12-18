"""Shared git provenance helpers for tools scripts."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def get_git_commit(repo_root: Optional[Path] = None) -> str:
    root = repo_root or _DEFAULT_REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_git_dirty(repo_root: Optional[Path] = None, *, default_on_error: bool = True) -> bool:
    root = repo_root or _DEFAULT_REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return default_on_error


def git_head(repo_root: Optional[Path] = None) -> str:
    return get_git_commit(repo_root)


def git_meta(repo_root: Optional[Path] = None) -> Dict[str, Any]:
    return {"git_commit": get_git_commit(repo_root), "git_dirty": get_git_dirty(repo_root)}
