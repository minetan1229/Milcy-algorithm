#!/usr/bin/env python3
"""Worktree-isolated scope lock and cross-worktree file lease manager.

- Per-worktree scope file:   $(git rev-parse --git-dir)/agent-scope.json
- Cross-worktree leases dir: $(git rev-parse --git-common-dir)/agent-leases/<worktree_id>.json

Because both paths live inside Git's internal metadata directories, they never
appear in `git status`, never conflict on merge, and automatically stay isolated
across concurrent `git worktree` sessions while still preventing two worktrees
from editing the same production file simultaneously.

Usage:
  python .agents/scope_manager.py lock --files milcy/aero/vlm.py --max-lines 60 --repro-test tests/test_vlm_aero.py::test_foo
  python .agents/scope_manager.py status
  python .agents/scope_manager.py check
  python .agents/scope_manager.py release
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

CHECKS_DIR = Path(__file__).resolve().parent / "checks"
sys.path.insert(0, str(CHECKS_DIR))

from common import (
    get_current_branch,
    get_git_common_dir,
    get_git_dir,
    get_repo_root,
    get_worktree_id,
    list_active_worktree_paths,
    normalize_relpath,
)

DEFAULT_LEASE_TTL_SECONDS = 6 * 3600  # 6 hours stale lease cleanup


def get_scope_path(repo_root: Path, *, git_dir: Path | None = None) -> Path:
    return (git_dir or get_git_dir(repo_root)) / "agent-scope.json"


def get_leases_dir(repo_root: Path, *, common_dir: Path | None = None) -> Path:
    return (common_dir or get_git_common_dir(repo_root)) / "agent-leases"


def load_scope(repo_root: Path, *, git_dir: Path | None = None) -> dict[str, Any] | None:
    path = get_scope_path(repo_root, git_dir=git_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _is_lease_stale(lease: dict[str, Any], active_worktrees: set[Path] | None, now: float, ttl: float) -> bool:
    updated_at = float(lease.get("updated_at", lease.get("created_at", 0.0)))
    if ttl > 0 and (now - updated_at) > ttl:
        return True
    wt_root = lease.get("worktree_path")
    if active_worktrees is not None and isinstance(wt_root, str) and wt_root:
        resolved = Path(wt_root).resolve()
        if not resolved.exists() or resolved not in active_worktrees:
            return True
    return False


def list_active_leases(
    repo_root: Path,
    *,
    common_dir: Path | None = None,
    active_worktrees: set[Path] | None = None,
    ttl_seconds: float = DEFAULT_LEASE_TTL_SECONDS,
    prune_stale: bool = True,
) -> list[dict[str, Any]]:
    leases_dir = get_leases_dir(repo_root, common_dir=common_dir)
    if not leases_dir.is_dir():
        return []
    now = time.time()
    wt_set = active_worktrees if active_worktrees is not None else list_active_worktree_paths(repo_root)
    active: list[dict[str, Any]] = []
    for lease_file in sorted(leases_dir.glob("*.json")):
        try:
            data = json.loads(lease_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if _is_lease_stale(data, wt_set, now, ttl_seconds):
            if prune_stale:
                lease_file.unlink(missing_ok=True)
            continue
        active.append(data)
    return active


def find_lease_conflicts(
    target_files: list[str],
    repo_root: Path,
    *,
    worktree_id: str | None = None,
    common_dir: Path | None = None,
    active_worktrees: set[Path] | None = None,
) -> list[str]:
    """Return conflict descriptions if any other active worktree holds a lease on target_files."""
    my_id = worktree_id or get_worktree_id(repo_root)
    wanted = {normalize_relpath(p, repo_root) for p in target_files}
    if not wanted:
        return []

    conflicts: list[str] = []
    for lease in list_active_leases(repo_root, common_dir=common_dir, active_worktrees=active_worktrees):
        other_id = str(lease.get("worktree_id", ""))
        if other_id == my_id:
            continue
        other_files = {normalize_relpath(str(p), repo_root) for p in lease.get("target_files", [])}
        overlap = sorted(wanted & other_files)
        if overlap:
            other_branch = lease.get("branch") or "unknown"
            conflicts.append(
                f"Lease conflict with worktree '{other_id}' (branch '{other_branch}'): {', '.join(overlap)}"
            )
    return conflicts


def acquire_scope(
    target_files: list[str],
    repo_root: Path,
    *,
    target_functions: list[str] | None = None,
    max_lines: int | None = None,
    repro_test: str | None = None,
    git_dir: Path | None = None,
    common_dir: Path | None = None,
    worktree_id: str | None = None,
    active_worktrees: set[Path] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Lock target_files in the worktree-local scope and register a cross-worktree lease."""
    normalized_files = sorted({normalize_relpath(p, repo_root) for p in target_files if p.strip()})
    if not normalized_files:
        return None, ["At least one target file is required to lock a scope."]

    my_id = worktree_id or get_worktree_id(repo_root)
    conflicts = find_lease_conflicts(
        normalized_files,
        repo_root,
        worktree_id=my_id,
        common_dir=common_dir,
        active_worktrees=active_worktrees,
    )
    if conflicts:
        return None, conflicts

    now = time.time()
    record: dict[str, Any] = {
        "worktree_id": my_id,
        "worktree_path": repo_root.resolve().as_posix(),
        "branch": get_current_branch(repo_root) or "detached",
        "target_files": normalized_files,
        "target_functions": sorted({f.strip() for f in (target_functions or []) if f.strip()}),
        "max_lines": max_lines,
        "repro_test": repro_test or "",
        "created_at": now,
        "updated_at": now,
    }

    scope_path = get_scope_path(repo_root, git_dir=git_dir)
    scope_path.parent.mkdir(parents=True, exist_ok=True)
    scope_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    leases_dir = get_leases_dir(repo_root, common_dir=common_dir)
    leases_dir.mkdir(parents=True, exist_ok=True)
    lease_path = leases_dir / f"{my_id}.json"
    lease_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record, []


def release_scope(
    repo_root: Path,
    *,
    git_dir: Path | None = None,
    common_dir: Path | None = None,
    worktree_id: str | None = None,
) -> None:
    my_id = worktree_id or get_worktree_id(repo_root)
    get_scope_path(repo_root, git_dir=git_dir).unlink(missing_ok=True)
    (get_leases_dir(repo_root, common_dir=common_dir) / f"{my_id}.json").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage worktree-isolated agent scope and cross-worktree leases.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lock = sub.add_parser("lock", help="Lock target files for this worktree and acquire cross-worktree lease.")
    p_lock.add_argument("--files", nargs="+", required=True, help="Allowed production file paths.")
    p_lock.add_argument("--functions", nargs="*", default=[], help="Optional target function/method names.")
    p_lock.add_argument("--max-lines", type=int, default=None, help="Optional core changed line budget.")
    p_lock.add_argument("--repro-test", default="", help="Optional reproduction pytest node ID.")

    sub.add_parser("status", help="Show current worktree scope and all active worktree leases.")
    sub.add_parser("check", help="Check current worktree scope against active cross-worktree leases.")
    sub.add_parser("release", help="Release this worktree's scope lock and file lease.")

    args = parser.parse_args(argv)
    root = get_repo_root()

    if args.cmd == "lock":
        record, errors = acquire_scope(
            args.files,
            root,
            target_functions=args.functions,
            max_lines=args.max_lines,
            repro_test=args.repro_test,
        )
        if errors or record is None:
            for err in errors:
                print(f"[BLOCKED] {err}", file=sys.stderr)
            return 2
        print(
            f"[OK] scope locked ({record['worktree_id']}): files={','.join(record['target_files'])}"
            + (f" max_lines={record['max_lines']}" if record["max_lines"] is not None else "")
        )
        return 0

    if args.cmd == "status":
        scope = load_scope(root)
        if scope:
            print(f"Current worktree scope ({scope.get('worktree_id')}): {scope.get('target_files')}")
        else:
            print("Current worktree scope: (none)")
        leases = list_active_leases(root)
        print(f"Active cross-worktree leases ({len(leases)}):")
        for lease in leases:
            print(f"  - {lease.get('worktree_id')} [{lease.get('branch')}]: {lease.get('target_files')}")
        return 0

    if args.cmd == "check":
        scope = load_scope(root)
        if not scope:
            print("[OK] no active scope lock in this worktree")
            return 0
        conflicts = find_lease_conflicts(scope.get("target_files", []), root)
        if conflicts:
            for err in conflicts:
                print(f"[BLOCKED] {err}", file=sys.stderr)
            return 2
        print("[OK] scope lease has no conflicts")
        return 0

    if args.cmd == "release":
        release_scope(root)
        print("[OK] scope and lease released")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
