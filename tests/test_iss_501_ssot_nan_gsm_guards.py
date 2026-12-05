"""Regression tests for ISS-501: SSOT unification, NaN/Inf guards, elastica fail-closed, paper_gsm bounds, 6DoF dt/duration validation."""

from __future__ import annotations

import math

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.compiler import paper_thickness_m
from milcy.origami.domain import MAX_PAPER_GSM, MIN_PAPER_GSM


def _dummy_polar() -> VLMPolar:
    return VLMPolar(
        cl0=0.15,
        cl_alpha=3.2,
        cm0=0.02,
        cm_alpha=-0.35,
        cd0=0.025,
        induced_k=0.12,
        cl_max=0.9,
        stall_alpha_deg=18.0,
        static_margin_norm=0.5,
        ref_area_m2=0.03,
        ref_chord_m=0.18,
        ref_span_m=0.17,
        dihedral_deg=5.0,
        cl_beta=-0.07,
        cn_beta=0.04,
        cy_beta=-0.20,
        panel_count=40,
        valid=True,
    )


def test_ssot_split_rejected_and_clamped_bit_identical() -> None:
    """CHAOS-1: Out-of-range fold_count/dihedral_deg fail Tier 0 AND direct VLM/flex match SSOT clamped layout."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    base_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=1.3),
        wing=ParametricWingSpec(wingspan_ratio=0.90, dihedral_deg=15.0, elevon_left_deg=3.0, elevon_right_deg=3.0),
        paper_gsm=50.0,
    )
    hack_cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=10_000_000, taper_ratio=0.65, nose_length_ratio=0.35, nose_ballast_g=1.3),
        wing=ParametricWingSpec(wingspan_ratio=0.90, dihedral_deg=5000.0, elevon_left_deg=3.0, elevon_right_deg=3.0),
        paper_gsm=50.0,
    )

    c_base = adapter.compile_candidate(base_cfg, candidate_id="BASE")
    c_hack = adapter.compile_candidate(hack_cfg, candidate_id="HACK")

    valid_hack, reasons_hack = validate_tier0(c_hack)
    assert valid_hack is False
    assert c_hack.metadata["tier0_valid"] is False
    assert any("fold_count" in r for r in reasons_hack)
    assert any("dihedral_deg" in r for r in reasons_hack)

    res_hack = bench.evaluate_high_fidelity(c_hack)
    assert res_hack.valid is False
    assert res_hack.composite_score == 0.0

    # Defense-in-depth: even if build_polar / compute_aeroelastic_flex are called directly,
    # they must use SSOT layout params and match the legitimate clamped (fc=6, dih=15) design bit-for-bit.
    p_base = bench.build_polar(c_base, speed_mps=10.0)
    p_hack = bench.build_polar(c_hack, speed_mps=10.0)
    assert p_hack.cl_beta == p_base.cl_beta
    assert p_hack.dihedral_deg == p_base.dihedral_deg

    flex_base = bench.compute_aeroelastic_flex(c_base, p_base, speed_mps=10.0)
    flex_hack = bench.compute_aeroelastic_flex(c_hack, p_hack, speed_mps=10.0)
    assert flex_hack == flex_base


@pytest.mark.parametrize(
    "label,cfg",
    [
        (
            "nose_ballast_g=nan",
            ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=float("nan"))),
        ),
        (
            "fold_count=nan",
            ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=float("nan"))),  # type: ignore[arg-type]
        ),
        (
            "dihedral_deg=nan",
            ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=float("nan"))),
        ),
        (
            "grain_angle_deg=nan",
            ParametricOrigamiConfig(grain_angle_deg=float("nan")),
        ),
        (
            "paper_gsm=inf",
            ParametricOrigamiConfig(paper_gsm=float("inf")),
        ),
        (
            "keel_depth_ratio=-inf",
            ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=float("-inf"))),
        ),
    ],
)
def test_nan_inf_inputs_rejected_without_crash(label: str, cfg: ParametricOrigamiConfig) -> None:
    """CHAOS-4: NaN/Inf in any config field is rejected at Tier 0 with no silent clamp or crash."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()

    cand = adapter.compile_candidate(cfg, candidate_id=f"bad-{label}")
    assert cand.metadata["tier0_valid"] is False
    valid, reasons = validate_tier0(cand)
    assert valid is False
    assert any("Non-finite" in r for r in reasons), f"{label}: {reasons}"

    # Must not crash downstream evaluation (fail closed with score=0.0)
    res = bench.evaluate_candidate(cand)
    assert res.valid is False
    assert res.composite_score == 0.0


@pytest.mark.parametrize("bad_ballast", [-0.1, 1.51, 5.0])
def test_out_of_range_nose_ballast_rejected_without_smuggling(bad_ballast: float) -> None:
    """Out-of-range nose_ballast_g must be disqualified without silently clamping to 1.5g."""
    adapter = OrigamiAdapter()
    c_zero = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)))
    c_bad = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=bad_ballast)))

    valid, reasons = validate_tier0(c_bad)
    assert valid is False
    assert any("nose_ballast_g" in r for r in reasons)
    assert c_bad.geometry is not None and c_zero.geometry is not None
    # Must NOT have smuggled 1.5g ballast into mass
    assert math.isclose(c_bad.geometry.mass_kg, c_zero.geometry.mass_kg, rel_tol=1e-9)


def test_elastica_extreme_flex_and_nan_fail_closed_as_buckled() -> None:
    """CHAOS-3: RK4 divergence at EI=1e-8 or non-finite inputs fail closed as buckled, never stiffness_factor=1.0."""
    z_tip, y_tip, theta_tip = elastica_cantilever_tip(0.10, 5.0, 1.0e-8, n_steps=40, follower_load=True)
    assert math.isfinite(z_tip) and math.isfinite(y_tip) and math.isfinite(theta_tip)
    assert z_tip <= 0.0 or abs(theta_tip) > 0.5 * math.pi

    # Dead-load branch with extreme compliance or NaN also stays finite and buckled
    z_d, y_d, th_d = elastica_cantilever_tip(0.10, 5.0, float("nan"), n_steps=40, follower_load=False)
    assert math.isfinite(z_d) and math.isfinite(y_d) and math.isfinite(th_d)
    assert z_d <= 0.0 or abs(th_d) > 0.5 * math.pi

    # Benchmark aeroelastic flex with NaN grain_angle_deg must also fail closed as buckled (tip_ratio=1.0)
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark()
    c_valid = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0))
    polar = bench.build_polar(c_valid, speed_mps=10.0)
    c_nan_grain = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=80.0))
    object.__setattr__(c_nan_grain, "config", ParametricOrigamiConfig(paper_gsm=80.0, grain_angle_deg=float("nan")))
    tip_ratio, dihedral_shift, stiff_factor = bench.compute_aeroelastic_flex(c_nan_grain, polar, speed_mps=10.0)
    assert tip_ratio == 1.0
    assert dihedral_shift == 30.0
    assert stiff_factor < 0.20


@pytest.mark.parametrize("bad_gsm", [0.001, 10.0, 40.0, 49.9, 200.1, 300.0])
def test_paper_gsm_out_of_range_rejected_and_floor_unified(bad_gsm: float) -> None:
    """CHAOS-5 / REAL-3 / PHY-7: Out-of-range paper_gsm fails Tier 0 and uses unified MIN_PAPER_GSM floor."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=bad_gsm))
    valid, reasons = validate_tier0(cand)
    assert valid is False
    assert cand.metadata["tier0_valid"] is False
    assert any("paper_gsm" in r for r in reasons)

    # Unified floor: 0.001 gsm must not produce microgram spirit paper mass
    if bad_gsm < MIN_PAPER_GSM:
        assert cand.geometry is not None
        assert cand.geometry.mass_kg * 1000.0 >= 3.0
        assert paper_thickness_m(bad_gsm) == paper_thickness_m(MIN_PAPER_GSM)


@pytest.mark.parametrize("good_gsm", [MIN_PAPER_GSM, 80.0, 120.0, MAX_PAPER_GSM])
def test_paper_gsm_within_bounds_accepted(good_gsm: float) -> None:
    """Boundary values [50.0, 200.0] remain valid for backward compatibility."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(paper_gsm=good_gsm))
    valid, reasons = validate_tier0(cand)
    assert valid is True, f"paper_gsm={good_gsm} unexpectedly failed: {reasons}"


@pytest.mark.parametrize(
    "dt,duration_s",
    [
        (0.0, 6.0),
        (-0.002, 6.0),
        (float("nan"), 6.0),
        (float("inf"), 6.0),
        (0.002, float("inf")),
        (0.002, 0.0),
        (0.002, -1.0),
        (0.002, float("nan")),
        (1.0e-18, 6.0),
        (1.0e-308, 1.0e308),
        (0.002, 1.0e308),
        (0.002, 3000.0),
        (True, 6.0),
        (False, 6.0),
        (0.002, True),
        (0.002, False),
    ],
)
def test_flight_6dof_rejects_invalid_dt_and_duration(dt: float, duration_s: float) -> None:
    """CHAOS-9: Invalid dt or duration_s (including bool, DoS sub-us dt, and step overflow) must raise ValueError immediately."""
    sim = LightweightFlight6DoF()
    polar = _dummy_polar()
    with pytest.raises(ValueError):
        sim.simulate(polar=polar, mass_kg=0.006, launch_speed_mps=8.0, duration_s=duration_s, dt=dt)
