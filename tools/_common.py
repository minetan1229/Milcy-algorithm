"""Shared git provenance helpers for tools scripts."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def get_git_commit(repo_root: Optional[Path] = None) -> Tuple[str, bool]:
    root = repo_root or _DEFAULT_REPO_ROOT
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return commit, dirty
    except Exception:
        return "unknown", False


def git_head(repo_root: Optional[Path] = None) -> Tuple[str, bool]:
    return get_git_commit(repo_root)


def git_meta(repo_root: Optional[Path] = None) -> Dict[str, object]:
    commit, dirty = get_git_commit(repo_root)
    return {"git_commit": commit, "git_dirty": dirty}
