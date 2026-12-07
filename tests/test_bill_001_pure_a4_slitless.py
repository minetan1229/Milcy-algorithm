"""Regression tests for BILL-001: Pure A4 80gsm, zero-ballast, slitless developable trim & Tier-0 sanitization."""

from __future__ import annotations

import math

import pytest

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    PURE_A4_MASS_KG,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive


@pytest.mark.parametrize("has_winglet", [False, True])
@pytest.mark.parametrize("elevon_deg", [2.0, 5.0])
def test_bill001_slitless_developable_trim_zero_gap_and_positive_cm0(
    has_winglet: bool, elevon_deg: float
) -> None:
    """Slitless diagonal elevon must achieve 0.000mm gap under allow_elevon_slit=False and positive VLM cm0."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, dt=0.004, device="cpu")
    cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        grain_angle_deg=0.0,
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=0.0),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=3.5,
            elevon_left_deg=elevon_deg,
            elevon_right_deg=elevon_deg,
            has_winglet=has_winglet,
            winglet_angle_deg=45.0,
        ),
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"bill001-wl{int(has_winglet)}-el{elevon_deg}")
    assert cand.metadata["tier0_valid"] is True, cand.metadata["tier0_reasons"]
    assert cand.geometry is not None
    assert abs(cand.geometry.mass_kg - PURE_A4_MASS_KG) < 1.0e-6

    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    # Default check_uncut_continuity now enforces allow_elevon_slit=False
    ok_default, gap_default, viols_default = check_uncut_continuity(folded.pattern)
    assert ok_default is True, f"Slit detected: {viols_default}"
    assert gap_default <= 1.0e-6, f"Expected 0.000mm gap, got {gap_default * 1000.0:.6f}mm"

    ok_strict, gap_strict, viols_strict = check_uncut_continuity(
        folded.pattern, allow_elevon_slit=False
    )
    assert ok_strict is True, f"Strict uncut check failed: {viols_strict}"
    assert gap_strict <= 1.0e-6

    polar = bench.build_polar(cand, speed_mps=8.0)
    assert polar.valid is True
    assert polar.cm0 > 0.0, f"Expected positive cm0 for upward slitless trim, got {polar.cm0}"


@pytest.mark.parametrize(
    "bad_gsm",
    [float("-inf"), float("inf"), float("nan"), 0.001, 50.0, 78.9, 81.1, 100.0, 500.0],
)
def test_bill001_tier0_rejects_invalid_and_non_pure_a4_paper_gsm(bad_gsm: float) -> None:
    """Tier-0 must reject non-finite, out-of-range, and non-80gsm paper_gsm inputs."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(paper_gsm=bad_gsm)
    cand = adapter.compile_candidate(cfg, candidate_id="bill001-bad-gsm", include_macro=False)
    valid, reasons = validate_tier0(cand)
    assert cand.metadata["tier0_valid"] is False
    assert valid is False
    assert any("paper_gsm" in r for r in reasons), reasons


@pytest.mark.parametrize("bad_ballast", [0.1, 1.2, -0.1, float("nan"), float("inf")])
def test_bill001_tier0_rejects_nonzero_or_nonfinite_ballast(bad_ballast: float) -> None:
    """Tier-0 must reject any non-zero or non-finite nose_ballast_g in strict pure A4 mode."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        paper_gsm=80.0,
        nose=ParametricNoseSpec(nose_ballast_g=bad_ballast),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="bill001-bad-ballast", include_macro=False)
    valid, reasons = validate_tier0(cand)
    assert cand.metadata["tier0_valid"] is False
    assert valid is False
    assert any("nose_ballast_g" in r for r in reasons), reasons


@pytest.mark.parametrize("bad_grain", [90.0, -90.0, 45.0, float("nan"), float("inf")])
def test_bill001_tier0_rejects_non_long_grain_or_nonfinite_grain_angle(bad_grain: float) -> None:
    """Tier-0 must reject cross-grain (90 deg) and non-finite grain_angle_deg in strict pure A4 mode."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(paper_gsm=80.0, grain_angle_deg=bad_grain)
    cand = adapter.compile_candidate(cfg, candidate_id="bill001-bad-grain", include_macro=False)
    valid, reasons = validate_tier0(cand)
    assert cand.metadata["tier0_valid"] is False
    assert valid is False
    assert any("grain_angle_deg" in r for r in reasons), reasons


def test_bill001_pure_a4_search_does_not_go_extinct() -> None:
    """CLI-equivalent MAP-Elites search under pure A4 80gsm, 0g ballast, slitless trim must emerge valid elites."""
    adapter = OrigamiAdapter(strict_pure_a4=True)
    archive = MAPElitesGridArchive(
        bins=(6, 6, 6),
        ranges=((0.14, 0.28), (0.10, 0.65), (0.75, 1.85)),
    )
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu")
    engine = MAPElitesEngine(archive=archive, adapter=adapter, benchmark=bench, seed=42)
    engine.bootstrap_population(count=4, mcts_iterations=4)
    engine.run_iterations(iterations=6)

    elites = archive.get_elites()
    assert len(elites) >= 1, "Pure A4 search went extinct (0 elites)"
    has_pos_cm0 = False
    for cand in elites:
        assert 79.0 <= cand.config.paper_gsm <= 81.0
        assert cand.config.nose.nose_ballast_g == 0.0
        assert cand.config.grain_angle_deg == 0.0
        assert cand.geometry is not None
        assert math.isclose(cand.geometry.mass_kg, PURE_A4_MASS_KG, abs_tol=1.0e-4)
        vp = cand.metadata.get("vlm_polar", {})
        if vp.get("cm0", 0.0) > 0.0:
            has_pos_cm0 = True
    assert has_pos_cm0, "Expected at least one pure-A4 slitless elite with positive cm0"
