"""Verify docs/ORIGAMI_MODULE_INDEX.md stays synchronized with domain.py & genome.py AST (ID 8-3)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_DOC = REPO_ROOT / "docs" / "ORIGAMI_MODULE_INDEX.md"


def test_origami_module_index_covers_public_symbols() -> None:
    assert INDEX_DOC.is_file()
    content = INDEX_DOC.read_text(encoding="utf-8")

    for rel_path in ("milcy/origami/domain.py", "milcy/origami/genome.py"):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        public_symbols = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and not n.name.startswith("_")
        ]
        assert len(public_symbols) > 0
        missing = [sym for sym in public_symbols if f"`{sym}`" not in content]
        assert not missing, f"{INDEX_DOC.name} is missing public symbols from {rel_path}: {missing}"
