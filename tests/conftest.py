"""Session-scoped shared E2E fixtures to eliminate duplicate heavy pipeline/kit runs without reducing test coverage (Issue #113)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from milcy.cli import run_pipeline
from tools.prepare_field_test_kit import prepare_field_test_kit


@pytest.fixture(scope="session")
def shared_field_test_kit(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Dict[str, Any]]:
    """Generate a single pure-80gsm field test kit once per test session for read-only / CSV-analysis tests."""
    kit_dir = tmp_path_factory.mktemp("shared_field_test_kit") / "kit"
    manifest = prepare_field_test_kit(
        output_dir=kit_dir,
        iterations=2,
        seed=42,
        duration_s=2.0,
        throws_per_plane=10,
        dpi=72,
        render_sheets=True,
    )
    return kit_dir, manifest


@pytest.fixture(scope="session")
def shared_cli_pipeline_run(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Dict[str, Any]]:
    """Run the standard deterministic 4-stage CLI pipeline once per test session for E2E/schema assertions."""
    out_dir = tmp_path_factory.mktemp("shared_cli_pipeline") / "milcy_out"
    res = run_pipeline(
        iterations=6,
        seed=42,
        output_dir=str(out_dir),
        top_k=2,
        trim_iterations=4,
        bootstrap_count=3,
        mcts_iterations=8,
        device="cpu",
    )
    return out_dir, res
