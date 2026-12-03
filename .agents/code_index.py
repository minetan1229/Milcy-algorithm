#!/usr/bin/env python3
"""Lightweight AST-based SQLite code index for low-token symbol & line lookup.

Stores the index inside the worktree-local git directory by default
($(git rev-parse --git-dir)/code-index.sqlite) so it never pollutes git status
and stays isolated across parallel git worktrees.

Usage:
  python .agents/code_index.py build
  python .agents/code_index.py modules [prefix]
  python .agents/code_index.py find evaluate_mesh
  python .agents/code_index.py outline milcy/origami/domain.py
  python .agents/code_index.py sql "SELECT path, name, line_start, line_end FROM entries WHERE name LIKE '%vlm%'"
"""

from __future__ import annotations

import argparse
import ast
import sqlite3
import sys
from pathlib import Path

CHECKS_DIR = Path(__file__).resolve().parent / "checks"
sys.path.insert(0, str(CHECKS_DIR))

from common import get_git_dir, get_repo_root, iter_python_files, normalize_relpath

DEFAULT_INDEX_ROOTS = ["milcy", "tests", "tools", ".agents"]


def get_default_index_path(repo_root: Path) -> Path:
    return get_git_dir(repo_root) / "code-index.sqlite"


def _format_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases] if node.bases else []
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        args_str = ast.unparse(node.args)
        ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        sig = f"{prefix} {node.name}({args_str}){ret}"
        return sig if len(sig) <= 140 else f"{sig[:137]}..."
    return ""


def _extract_entries(
    py_file: Path, rel_path: str
) -> tuple[int, str, list[tuple[str, str, str, str | None, int, int, str]]]:
    source = py_file.read_text(encoding="utf-8", errors="replace")
    n_lines = len(source.splitlines())
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return n_lines, "", []
    doc = ast.get_docstring(tree) or ""
    summary = doc.splitlines()[0].strip() if doc.strip() else ""

    rows: list[tuple[str, str, str, str | None, int, int, str]] = []

    def _visit(node: ast.AST, parent: str | None = None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                start = getattr(child, "lineno", 0)
                end = getattr(child, "end_lineno", start)
                rows.append((rel_path, child.name, "class", parent, start, end, _format_signature(child)))
                qual = f"{parent}.{child.name}" if parent else child.name
                _visit(child, qual)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                start = getattr(child, "lineno", 0)
                end = getattr(child, "end_lineno", start)
                kind = "method" if parent else "function"
                rows.append((rel_path, child.name, kind, parent, start, end, _format_signature(child)))
                qual = f"{parent}.{child.name}" if parent else child.name
                _visit(child, qual)

    _visit(tree)
    return n_lines, summary, rows


def build_index(
    repo_root: Path | None = None,
    *,
    db_path: Path | None = None,
    roots: list[str] | None = None,
) -> tuple[Path, int, int]:
    """Build or refresh the AST SQLite index. Returns (db_path, file_count, entry_count)."""
    root = repo_root or get_repo_root()
    target_db = db_path or get_default_index_path(root)
    target_db.parent.mkdir(parents=True, exist_ok=True)
    scan_roots = roots if roots is not None else DEFAULT_INDEX_ROOTS

    conn = sqlite3.connect(str(target_db))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS files ("
            "path TEXT PRIMARY KEY, n_lines INTEGER NOT NULL, mtime REAL NOT NULL, summary TEXT NOT NULL DEFAULT '')"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            "path TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, "
            "parent TEXT, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, "
            "signature TEXT NOT NULL)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_path ON entries(path)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_name ON entries(name)")

        cols = {r[1] for r in conn.execute("PRAGMA table_info(files)").fetchall()}
        migrated = False
        if "summary" not in cols:
            conn.execute("ALTER TABLE files ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
            migrated = True
        existing_mtimes = {} if migrated else dict(conn.execute("SELECT path, mtime FROM files").fetchall())
        py_files = iter_python_files(root, scan_roots)
        current_paths: set[str] = set()

        for py_file in py_files:
            rel = normalize_relpath(str(py_file), root)
            current_paths.add(rel)
            mtime = py_file.stat().st_mtime
            if existing_mtimes.get(rel) == mtime:
                continue
            n_lines, summary, entries = _extract_entries(py_file, rel)
            conn.execute("DELETE FROM entries WHERE path = ?", (rel,))
            conn.execute(
                "INSERT OR REPLACE INTO files(path, n_lines, mtime, summary) VALUES (?, ?, ?, ?)",
                (rel, n_lines, mtime, summary),
            )
            if entries:
                conn.executemany(
                    "INSERT INTO entries(path, name, kind, parent, line_start, line_end, signature) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    entries,
                )

        removed = set(existing_mtimes) - current_paths
        for rel in removed:
            conn.execute("DELETE FROM files WHERE path = ?", (rel,))
            conn.execute("DELETE FROM entries WHERE path = ?", (rel,))

        conn.commit()
        file_count = int(conn.execute("SELECT COUNT(*) FROM files").fetchone()[0])
        entry_count = int(conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        return target_db, file_count, entry_count
    finally:
        conn.close()


def find_symbols(
    pattern: str,
    repo_root: Path | None = None,
    *,
    db_path: Path | None = None,
    limit: int = 30,
) -> list[tuple[str, str, str, str | None, int, int, str]]:
    root = repo_root or get_repo_root()
    target_db = db_path or get_default_index_path(root)
    if not target_db.is_file():
        build_index(root, db_path=target_db)
    conn = sqlite3.connect(str(target_db))
    try:
        like_pat = f"%{pattern}%"
        return list(
            conn.execute(
                "SELECT path, name, kind, parent, line_start, line_end, signature "
                "FROM entries WHERE name LIKE ? OR path LIKE ? "
                "ORDER BY path, line_start LIMIT ?",
                (like_pat, like_pat, limit),
            ).fetchall()
        )
    finally:
        conn.close()


def outline_file(
    file_path: str,
    repo_root: Path | None = None,
    *,
    db_path: Path | None = None,
) -> tuple[int, list[tuple[str, str, str | None, int, int, str]]]:
    root = repo_root or get_repo_root()
    target_db = db_path or get_default_index_path(root)
    if not target_db.is_file():
        build_index(root, db_path=target_db)
    rel = normalize_relpath(file_path, root)
    conn = sqlite3.connect(str(target_db))
    try:
        row = conn.execute("SELECT n_lines FROM files WHERE path = ?", (rel,)).fetchone()
        n_lines = int(row[0]) if row else 0
        entries = list(
            conn.execute(
                "SELECT name, kind, parent, line_start, line_end, signature "
                "FROM entries WHERE path = ? ORDER BY line_start",
                (rel,),
            ).fetchall()
        )
        return n_lines, entries
    finally:
        conn.close()



def list_modules(
    prefix: str = "",
    repo_root: Path | None = None,
    *,
    db_path: Path | None = None,
) -> list[tuple[str, int, str]]:
    """Return (path, n_lines, first_docstring_line) for indexed Python modules."""
    root = repo_root or get_repo_root()
    target_db = db_path or get_default_index_path(root)
    if not target_db.is_file():
        build_index(root, db_path=target_db)
    conn = sqlite3.connect(str(target_db))
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(files)").fetchall()}
        if "summary" not in cols:
            conn.close()
            build_index(root, db_path=target_db)
            conn = sqlite3.connect(str(target_db))
        norm = prefix.replace("\\", "/").lstrip("./")
        if norm:
            rows = conn.execute(
                "SELECT path, n_lines, summary FROM files WHERE path LIKE ? ORDER BY path",
                (f"{norm}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT path, n_lines, summary FROM files ORDER BY path"
            ).fetchall()
        return [(str(p), int(n), str(s)) for p, n, s in rows]
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and query the AST SQLite code index.")
    parser.add_argument("--db", default=None, help="Override SQLite index path.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="Build or refresh the AST code index.")

    p_find = sub.add_parser("find", help="Find classes/functions/methods matching a substring.")
    p_find.add_argument("pattern", help="Substring to match against symbol name or path.")
    p_find.add_argument("--limit", type=int, default=30, help="Max results to display.")

    p_mod = sub.add_parser("modules", help="List indexed Python modules with line counts and 1-line summaries.")
    p_mod.add_argument("prefix", nargs="?", default="", help="Optional path prefix filter (e.g. milcy/origami).")

    p_out = sub.add_parser("outline", help="Print compact symbol outline with line ranges for one file.")
    p_out.add_argument("path", help="Repo-relative path to a Python file.")

    p_sql = sub.add_parser("sql", help="Run a read-only SELECT query against the index.")
    p_sql.add_argument("query", help="SQL SELECT statement.")

    args = parser.parse_args(argv)
    root = get_repo_root()
    db_path = Path(args.db) if args.db else get_default_index_path(root)

    if args.cmd == "build":
        path, n_files, n_entries = build_index(root, db_path=db_path)
        print(f"[OK] code_index: {n_files} files, {n_entries} symbols -> {path}")
        return 0

    if args.cmd == "modules":
        mods = list_modules(args.prefix, root, db_path=db_path)
        for path, n_lines, summary in mods:
            note = f" | {summary}" if summary else ""
            print(f"{path} ({n_lines}L){note}")
        return 0

    if args.cmd == "find":
        rows = find_symbols(args.pattern, root, db_path=db_path, limit=args.limit)
        if not rows:
            print(f"(no symbols matching '{args.pattern}')")
            return 0
        for path, name, kind, parent, start, end, sig in rows:
            qual = f"{parent}.{name}" if parent else name
            print(f"{path}:{start}-{end} [{kind}] {qual} | {sig}")
        return 0

    if args.cmd == "outline":
        n_lines, entries = outline_file(args.path, root, db_path=db_path)
        rel = normalize_relpath(args.path, root)
        print(f"{rel} ({n_lines} lines, {len(entries)} symbols)")
        for name, kind, parent, start, end, sig in entries:
            indent = "  " if parent else ""
            print(f"{indent}{start:>4}-{end:<4} {sig}")
        return 0

    if args.cmd == "sql":
        sql_text = args.query.strip()
        if not sql_text.upper().startswith("SELECT"):
            print("[FAIL] Only read-only SELECT queries are allowed.", file=sys.stderr)
            return 2
        if not db_path.is_file():
            build_index(root, db_path=db_path)
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            for row in conn.execute(sql_text).fetchall():
                print("\t".join("" if v is None else str(v) for v in row))
        finally:
            conn.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
