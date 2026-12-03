#!/usr/bin/env python3
"""Google Antigravity lifecycle hooks adapter for Milcy-algorithm.

Implements the official Antigravity JSON stdin/stdout contract for:
  - SessionStart: builds/refreshes the worktree-local AST SQLite code index.
  - PreToolUse:   blocks dangerous shell commands, hard-blocked protected files,
                  out-of-scope production edits, and cross-worktree lease conflicts.
  - Stop:         runs `.agents/verify.py --stop-hook` and returns
                  `{"decision": "continue", "reason": "..."}` on failure, with
                  automatic 2-Strike stop when `executionNum >= 2`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

AGENTS_DIR = Path(__file__).resolve().parent
CHECKS_DIR = AGENTS_DIR / "checks"
sys.path.insert(0, str(AGENTS_DIR))
sys.path.insert(0, str(CHECKS_DIR))

from check_command import check_command_string
from check_protected_files import check_protected_paths
from code_index import build_index
from common import get_repo_root, load_policy, normalize_relpath
from scope_manager import find_lease_conflicts, load_scope

MAX_STOP_CONTINUATIONS = 2


def _read_stdin_json() -> dict[str, Any]:
    if sys.stdin.isatty():
        return {}
    raw = sys.stdin.read().strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def _resolve_root(payload: dict[str, Any]) -> Path:
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip() and Path(cwd).exists():
        return get_repo_root(Path(cwd))
    ws = payload.get("workspacePaths")
    if isinstance(ws, list):
        for item in ws:
            if isinstance(item, str) and item.strip() and Path(item).exists():
                return get_repo_root(Path(item))
    return get_repo_root()


def handle_session_start(payload: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or _resolve_root(payload)
    try:
        _, n_files, n_entries = build_index(root)
    except Exception:
        return {}
    msg = (
        f"Milcy AST code index ready ({n_files} files, {n_entries} symbols). "
        "Use `python .agents/code_index.py find <symbol>` or `outline <path>` before reading large files, "
        "and lock target files with `python .agents/scope_manager.py lock --files <path>` before editing."
    )
    return {"injectSteps": [{"systemMessage": {"systemMessage": msg, "metadata": {"source": "milcy-harness"}}}]}


def _extract_edit_path(args: dict[str, Any]) -> str | None:
    for key in ("Path", "path", "file_path", "TargetFile", "target_file"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_command_line(args: dict[str, Any]) -> str | None:
    for key in ("CommandLine", "command", "cmd"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def handle_pre_tool_use(
    payload: dict[str, Any],
    repo_root: Path | None = None,
    *,
    git_dir: Path | None = None,
    common_dir: Path | None = None,
    worktree_id: str | None = None,
    active_worktrees: set[Path] | None = None,
) -> dict[str, Any]:
    root = repo_root or _resolve_root(payload)
    tool_call = payload.get("toolCall")
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}

    tool_name = str(tool_call.get("name", ""))
    args = tool_call.get("args")
    if not isinstance(args, dict):
        args = {}

    if tool_name == "run_command":
        cmd = _extract_command_line(args)
        if cmd:
            violations = check_command_string(cmd, root)
            if violations:
                return {"decision": "deny", "reason": "; ".join(violations)}
        return {"decision": "allow"}

    if tool_name in ("write_file", "edit_file"):
        target = _extract_edit_path(args)
        if not target:
            return {"decision": "allow"}

        rel = normalize_relpath(target, root)

        # 1. Hard-blocked protected files (allow guarded files here; Stop gate checks test pairing)
        hard_violations = check_protected_paths([rel], root, allow_guarded=True)
        if hard_violations:
            return {"decision": "deny", "reason": "; ".join(hard_violations)}

        # 2. Worktree-local scope lock on production files
        policy = load_policy(root)
        core_roots = [str(r).rstrip("/") for r in policy.get("verify_policy", {}).get("core_roots", ["milcy"])]
        is_core = any(rel == r or rel.startswith(f"{r}/") for r in core_roots)

        scope = load_scope(root, git_dir=git_dir)
        if is_core and scope:
            allowed = {normalize_relpath(str(p), root) for p in scope.get("target_files", [])}
            if allowed and rel not in allowed:
                return {
                    "decision": "deny",
                    "reason": f"Out-of-scope edit blocked for '{rel}' (locked scope: {', '.join(sorted(allowed))}).",
                }

        # 3. Cross-worktree lease conflict check
        conflicts = find_lease_conflicts(
            [rel],
            root,
            worktree_id=worktree_id,
            common_dir=common_dir,
            active_worktrees=active_worktrees,
        )
        if conflicts:
            return {"decision": "deny", "reason": "; ".join(conflicts)}

        return {"decision": "allow"}

    return {"decision": "allow"}


def handle_stop(
    payload: dict[str, Any],
    repo_root: Path | None = None,
    *,
    verify_runner: Any | None = None,
) -> dict[str, Any]:
    # Allow stop immediately on non-normal termination or active background work.
    term_reason = str(payload.get("terminationReason", "NO_TOOL_CALL"))
    if term_reason and term_reason != "NO_TOOL_CALL":
        return {"decision": ""}
    if payload.get("fullyIdle") is False:
        return {"decision": ""}

    # 2-Strike stop guard: prevent infinite continuation loops and token burn.
    try:
        exec_num = int(payload.get("executionNum", 0))
    except (TypeError, ValueError):
        exec_num = 0
    if exec_num >= MAX_STOP_CONTINUATIONS:
        return {"decision": ""}

    root = repo_root or _resolve_root(payload)

    if verify_runner is not None:
        returncode, output = verify_runner(root)
    else:
        proc = subprocess.run(
            [sys.executable, str(root / ".agents" / "verify.py"), "--stop-hook"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ},
            check=False,
        )
        returncode = proc.returncode
        output = (proc.stderr or proc.stdout or "").strip()

    if returncode == 0:
        return {"decision": ""}

    attempt_num = exec_num + 1
    reason = (
        f"Milcy verification gate failed (strike {attempt_num}/{MAX_STOP_CONTINUATIONS}). "
        f"Fix the failure below without weakening tests or expanding scope:\n{output}"
    )
    return {"decision": "continue", "reason": reason}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Antigravity lifecycle hook adapter for Milcy-algorithm.")
    parser.add_argument("event", choices=["session-start", "pre-tool-use", "stop"])
    args = parser.parse_args(argv)

    payload = _read_stdin_json()
    if args.event == "session-start":
        result = handle_session_start(payload)
    elif args.event == "pre-tool-use":
        result = handle_pre_tool_use(payload)
    else:
        result = handle_stop(payload)

    print(json.dumps(result, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
