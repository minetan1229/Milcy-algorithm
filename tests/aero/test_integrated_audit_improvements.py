"""Regression tests for integrated non-conflicting audit improvements (TO-G07, Stage 4 SSOT, 6DoF passivity, Tier-0 grain, CFD/STL/A4)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus
from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs
from milcy.eval.robustness import (
    STAGE4_DEFAULT_N_CHORD,
    STAGE4_DEFAULT_N_SPAN,
    RobustnessEvaluator,
    derive_stage4_flight_seeds,
)
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0


def test_to_g07_exact_inextensible_elastica_foreshortening_z_tip_sq() -> None:
    """TO-G07: compute_aeroelastic_flex_detailed uses exact (z_tip/L)^2 foreshortening with 0.55 floor."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="to-g07-check")
    polar = bench.build_polar(cand, speed_mps=10.0, n_span=10, n_chord=5)
    tip_r, dih, stiff, f_eff = bench.compute_aeroelastic_flex_detailed(cand, polar, speed_mps=10.0)
    tip_r3, dih3, stiff3 = bench.compute_aeroelastic_flex(cand, polar, speed_mps=10.0)
    assert (tip_r, dih, stiff) == (tip_r3, dih3, stiff3)
    assert 0.55 <= f_eff <= 1.0 + 1.0e-12


def test_stage4_vlm_grid_ssot_and_disjoint_dryden_seeds() -> None:
    """Stage 4 RobustnessEvaluator defaults to 12x6 VLM SSOT and disjoint per-flight seeds."""
    ev = RobustnessEvaluator(device="cpu")
    assert ev.n_span == STAGE4_DEFAULT_N_SPAN == 12
    assert ev.n_chord == STAGE4_DEFAULT_N_CHORD == 6
    s0 = set(derive_stage4_flight_seeds(0, 16))
    s1 = set(derive_stage4_flight_seeds(1, 16))
    assert len(s0) == 16 and len(s1) == 16
    assert s0.isdisjoint(s1)


def test_orthotropic_modulus_and_elastica_contract_preserved() -> None:
    """orthotropic_spanwise_modulus rejects non-positive anisotropy/invalid Poisson; elastica keeps ValueError on NaN."""
    assert math.isnan(orthotropic_spanwise_modulus(4.5e9, anisotropy_ratio=0.0, grain_angle_deg=0.0))
    assert math.isnan(orthotropic_spanwise_modulus(4.5e9, anisotropy_ratio=1.0, grain_angle_deg=0.0, nu_md_cd=1.2))
    with pytest.raises(ValueError):
        elastica_cantilever_tip(float("nan"), 1.0, 1.0e-3, follower_load=False)


def test_flight_6dof_rejects_non_passive_damping_and_nonpositive_ref_speed() -> None:
    """6DoF simulate_batch must reject positive rotational damping (cl_p/cm_q/cn_r > 0) and ref_speed_mps <= 0."""
    sim = LightweightFlight6DoF(device="cpu")
    base = VLMPolar(
        cl0=0.1,
        cl_alpha=3.2,
        cm0=0.02,
        cm_alpha=-0.35,
        cd0=0.025,
        induced_k=0.18,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        static_margin_norm=0.12,
        dihedral_deg=5.0,
        ref_area_m2=0.025,
        ref_chord_m=0.18,
        ref_span_m=0.18,
        panel_count=50,
    )
    for bad in (
        replace(base, cl_p=0.1),
        replace(base, cm_q=0.1),
        replace(base, cn_r=0.1),
        replace(base, ref_speed_mps=0.0),
    ):
        res = sim.simulate_batch([bad], masses_kg=[0.005], launch_speeds_mps=[8.0])[0]
        assert res.diverged is True
        assert res.status == "invalid_input"


def test_tier0_enforces_grain_angle_zero() -> None:
    """validate_tier0 rejects non-zero grain_angle_deg under pure A4 longitudinal grain SSOT."""
    cand90 = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(grain_angle_deg=90.0), candidate_id="grain-90")
    ok, reasons = validate_tier0(cand90)
    assert ok is False
    assert any("grain_angle_deg" in r for r in reasons)


def test_openfoam_cm_tail_std_and_stl_cli_default_and_a4_nose_clip(tmp_path: Path) -> None:
    """parse_openfoam_force_coeffs exposes cm_tail_std, export_origami_stl defaults to 0.8mm, and A4 clips nose creases."""
    fc = tmp_path / "coefficient.dat"
    rows = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(1, 21):
        cm = 0.400 if i % 2 == 0 else -0.400
        rows.append(f"{i} 0.030 0.000 0.160 0.000 {cm:.3f} 0.000\n")
    fc.write_text("".join(rows), encoding="utf-8")
    parsed = parse_openfoam_force_coeffs(fc)
    assert "cm_tail_std" in parsed and parsed["cm_tail_std"] > 0.3
    assert parsed["converged"] == 0.0

    src = Path("tools/export_origami_stl.py").read_text(encoding="utf-8")
    assert "default=0.8" in src

    from tools.generate_printable_a4 import _clip_nose_crease_segment

    q0, q1 = _clip_nose_crease_segment((0.1, 0.0), (0.4, 1.0), is_left=True, nose_length_ratio=0.35)
    assert min(q0[1], q1[1]) >= 1.0 - 0.35 - 0.05 - 1.0e-6
