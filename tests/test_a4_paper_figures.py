"""Regression tests for representative A4 paper crease pattern & folding-step figures (ID 10-2)."""

from __future__ import annotations

from pathlib import Path

from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools.generate_a4_paper_figures import (
    DEFAULT_CREASE_STEM,
    DEFAULT_STEPS_STEM,
    generate_a4_paper_figures,
    representative_strict_v2_config,
)


def test_representative_config_passes_strict_v2() -> None:
    cfg = representative_strict_v2_config()
    cand = OrigamiAdapter().compile_candidate(cfg, candidate_id="rep_strict_v2_test")
    ok, reasons = validate_tier0(cand, strict_v2=True)
    assert ok, f"Representative config must pass strict_v2, got: {reasons}"


def test_archived_a4_paper_figures_exist() -> None:
    for stem in (DEFAULT_CREASE_STEM, DEFAULT_STEPS_STEM):
        png = stem.with_suffix(".png")
        svg = stem.with_suffix(".svg")
        assert png.is_file() and png.stat().st_size > 10_000
        assert svg.is_file() and svg.stat().st_size > 5_000


def test_generate_a4_paper_figures_to_tmp(tmp_path: Path) -> None:
    paths = generate_a4_paper_figures(
        crease_stem=tmp_path / "crease",
        steps_stem=tmp_path / "steps",
        dpi=100,
    )
    assert len(paths) == 4
    for p in paths:
        assert p.is_file() and p.stat().st_size > 2_000
