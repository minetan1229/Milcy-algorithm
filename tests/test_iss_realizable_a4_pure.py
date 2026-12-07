"""Regression tests for ISS-01: strict A4 pure-paper specification (80 gsm, zero ballast, A4 envelope)."""

from __future__ import annotations

import math
import random

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    AircraftCandidate,
    AirframeGeometry,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import PAPER_BULK_DENSITY_KGM3, paper_thickness_m
from milcy.origami.genome import OrigamiGenome, fold_genome
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import (
    crossover_parametric_config,
    mutate_parametric_config,
    sample_diverse_config,
)


@pytest.mark.parametrize(
    "ballast_g",
    [0.1, 1.3, 50.0, 9999.0, float("nan"), float("inf"), float("-inf"), -0.5],
)
def test_iss01_external_nose_ballast_is_strictly_rejected(ballast_g: float) -> None:
    """Any non-zero or non-finite nose_ballast_g must fail Tier 0 without silent 1.5g clamping."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=ballast_g))
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss01-ballast-{ballast_g}")
    ok, reasons = validate_tier0(cand)
    assert cand.metadata["tier0_valid"] is False
    assert ok is False
    assert any("ballast" in r.lower() for r in reasons), f"Missing ballast reason: {reasons}"
    # Verify silent 1.5g clamp bug is eliminated for extreme values
    if math.isfinite(ballast_g) and ballast_g > 10.0 and cand.geometry is not None:
        assert cand.geometry.mass_kg > 0.015, "Extreme ballast was silently clamped to 1.5g"


@pytest.mark.parametrize(
    "gsm",
    [float("-inf"), -100.0, 0.0, 1.0e-6, 5.0, 15.0, 60.0, 100.0, 250.0, float("nan"), float("inf")],
)
def test_iss01_out_of_range_or_nonfinite_paper_gsm_is_rejected(gsm: float) -> None:
    """paper_gsm outside [75, 85] gsm or non-finite must fail Tier 0 while lower-level density stays consistent."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(paper_gsm=gsm)
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss01-gsm-{gsm}")
    ok, reasons = validate_tier0(cand)
    assert cand.metadata["tier0_valid"] is False
    assert ok is False
    assert any("paper_gsm" in r for r in reasons), f"Missing paper_gsm reason: {reasons}"

    # Verify fold_genome and paper_thickness_m preserve consistent bulk density (no 1e-3 vs 20.0 collapse)
    assert cand.raw_genome is not None
    folded = fold_genome(cand.raw_genome, paper_gsm=gsm)
    t_m = paper_thickness_m(gsm)
    assert math.isfinite(folded.mass_kg) and folded.mass_kg > 0.0
    assert math.isfinite(t_m) and t_m > 0.0
    apparent_rho = folded.mass_kg / (folded.total_area_m2 * t_m)
    assert math.isclose(apparent_rho, PAPER_BULK_DENSITY_KGM3, rel_tol=1.0e-6)


def test_iss01_default_a4_pure_paper_candidate_passes_tier0() -> None:
    """Default 80 gsm pure-paper A4 config (0 g ballast) must pass Tier 0 with ~4.9896 g mass."""
    cfg = ParametricOrigamiConfig()
    assert cfg.paper_gsm == 80.0
    assert cfg.nose.nose_ballast_g == 0.0
    assert math.isclose(paper_thickness_m(cfg.paper_gsm), 0.0001, rel_tol=1.0e-9)

    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="iss01-default-80gsm")
    ok, reasons = validate_tier0(cand)
    assert ok is True, f"Default pure A4 candidate rejected: {reasons}"
    assert cand.metadata["tier0_valid"] is True
    assert cand.geometry is not None
    assert math.isclose(cand.geometry.mass_kg, 0.0049896, rel_tol=1.0e-4)


def test_iss01_huge_594mm_sheet_and_raw_genome_none_ufo_are_rejected() -> None:
    """Non-A4 huge sheet (594mm) and raw_genome=None 250m UFO must both be rejected by validate_tier0."""
    adapter = OrigamiAdapter()
    base = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss01-base")
    assert base.raw_genome is not None and base.geometry is not None

    huge_genome = OrigamiGenome(
        steps=base.raw_genome.steps,
        sheet=[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)],
        key="iss01-huge-594mm",
        label="Huge 594mm sheet",
    )
    cand_huge = AircraftCandidate(
        candidate_id="iss01-huge-594mm",
        config=ParametricOrigamiConfig(),
        step_count=base.step_count,
        raw_genome=huge_genome,
        geometry=base.geometry,
    )
    ok_huge, reasons_huge = validate_tier0(cand_huge)
    assert ok_huge is False
    assert any("sheet outline bounding box" in r.lower() for r in reasons_huge), reasons_huge

    ufo_geom = AirframeGeometry(
        mass_kg=500.0,
        wing_area_m2=1000.0,
        wingspan_m=0.20,
        chord_m=250.0,
        aspect_ratio=0.0008,
        cg_m=(0.0, 0.0, 0.0),
        keel_height_m=0.02,
        keel_length_m=0.10,
        keel_layers=4,
        step_count=10,
        planform_area_m2=50.0,
        planform_aspect_ratio=0.0008,
        penetrations=0,
        fold_valid=True,
    )
    cand_ufo = AircraftCandidate(
        candidate_id="iss01-ufo-250m",
        config=ParametricOrigamiConfig(),
        step_count=10,
        raw_genome=None,
        geometry=ufo_geom,
    )
    ok_ufo, reasons_ufo = validate_tier0(cand_ufo)
    assert ok_ufo is False
    assert any("raw_genome" in r for r in reasons_ufo), reasons_ufo
    assert any("chord" in r.lower() for r in reasons_ufo), reasons_ufo
    assert any("planform area" in r.lower() for r in reasons_ufo), reasons_ufo
    assert any("mass" in r.lower() for r in reasons_ufo), reasons_ufo


def test_iss01_generators_and_map_elites_seeds_stay_in_pure_a4_domain() -> None:
    """sample_diverse_config, mutate_parametric_config, crossover, and MAP-Elites seeds must stay in [75, 85] gsm and 0g ballast."""
    rng = random.Random(2026)
    samples = [sample_diverse_config(rng) for _ in range(40)]
    for cfg in samples:
        assert 75.0 <= cfg.paper_gsm <= 85.0
        assert cfg.nose.nose_ballast_g == 0.0

    for parent in samples[:20]:
        child = mutate_parametric_config(parent, mutation_rate=0.9, rng=rng)
        assert 75.0 <= child.paper_gsm <= 85.0
        assert child.nose.nose_ballast_g == 0.0

    for pa, pb in zip(samples[:10], samples[10:20]):
        xover = crossover_parametric_config(pa, pb, rng=rng)
        assert 75.0 <= xover.paper_gsm <= 85.0
        assert xover.nose.nose_ballast_g == 0.0

    archive = MAPElitesGridArchive(bins=(4, 4, 4))
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=DeterministicFlightBenchmark(duration_s=1.5, device="cpu"),
        seed=17,
    )
    engine.bootstrap_population(count=4, mcts_iterations=12)
    assert len(archive.cells) > 0
    for _, cand in archive.cells.values():
        assert 75.0 <= cand.config.paper_gsm <= 85.0
        assert cand.config.nose.nose_ballast_g == 0.0
        assert cand.metadata.get("tier0_valid") is True
