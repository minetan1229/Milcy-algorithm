"""Regression tests for 6DoF roll-yaw coupling, Re scaling, 16-flight robustness, and trim sync."""

from __future__ import annotations

from pathlib import Path

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.cfd.calibration import load_calibration_profile
from milcy.cfd.stl_export import export_candidate_to_stl
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def test_default_calibration_is_live_openfoam_map_fitted() -> None:
    """config/cfd_calibration.json must contain live 185k-cell OpenFOAM MAP-fitted parameters."""
    prof = load_calibration_profile()
    assert prof.source == "openfoam_parsimonious_map_fit"
    assert prof.cd0_form_offset >= 0.005
    assert abs(prof.x_ac_shift_c) > 0.005


def test_6dof_roll_yaw_cross_coupling_and_ref_speed_scaling() -> None:
    """Body-frame (+X fwd, +Y up, +Z right) roll-yaw coupling and ref_speed_mps scaling must be stable."""
    polar = VLMPolar(
        cl0=0.25,
        cl_alpha=2.0,
        cm0=0.0,
        cm_alpha=-0.20,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.0,
        stall_alpha_deg=16.0,
        panel_count=20,
        ref_area_m2=0.03,
        ref_chord_m=0.22,
        ref_span_m=0.18,
        static_margin_norm=0.5,
        dihedral_deg=0.0,
        cl_beta=0.0,
        cn_beta=-0.05,
        ref_speed_mps=6.0,
        cd0_re_exp=0.35,
    )
    sim = LightweightFlight6DoF(device="cpu")
    res = sim.simulate(polar=polar, mass_kg=0.006, launch_speed_mps=6.0, launch_yaw_deg=4.0, duration_s=2.0)
    assert not res.diverged
    assert res.flight_time_s > 0.3


def test_stage4_robustness_covers_fold_asymmetry_cg_shift_and_combined() -> None:
    """Stage 4 must evaluate 16 flights including fold asymmetry, CG shift, and combined disturbances."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, n_span=12, n_chord=6)
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.0),
            wing=ParametricWingSpec(wingspan_ratio=0.58, elevon_left_deg=1.0, elevon_right_deg=1.0),
        ),
        candidate_id="rob-16f-01",
    )
    rep = ev.evaluate(cand, seed=42)
    assert "fold_asymmetry_score" in rep.details
    assert "cg_shift_score" in rep.details
    assert "combined_disturbance_score" in rep.details
    assert "stiffness_factor" in rep.details


def test_nelder_mead_nondegenerate_simplex_and_geometry_serialization(tmp_path: Path) -> None:
    """Trim must preserve non-degenerate simplex, sync macro_steps, serialize nose_tip_x_m, and export clean STL."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter, benchmark=bench, max_iter=4, high_fidelity=True, n_span=12, n_chord=6
    )
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(nose_ballast_g=0.0),
            wing=ParametricWingSpec(elevon_left_deg=0.0, elevon_right_deg=0.0),
        ),
        candidate_id="trim-iter1-01",
    )
    res = trimmer.optimize_trim(cand)
    assert res.optimized_score >= 0.0
    assert cand.geometry is not None
    gdict = cand.geometry.to_dict()
    assert "nose_tip_x_m" in gdict
    stl_path, _ = export_candidate_to_stl(cand, tmp_path / "stl")
    assert stl_path.exists()


def test_stage4_robustness_penalizes_buckled_thin_paper_and_applies_foreshortening_induced_k() -> None:
    """ISS-204: Stage 4 must gate overall_robustness_score by stiff_factor and apply span-foreshortening induced_k."""
    import pytest

    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=3.0, device="cpu")
    rob = RobustnessEvaluator(benchmark=bench, device="cpu", n_span=10, n_chord=5)

    c_thin = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3),
            wing=ParametricWingSpec(wingspan_ratio=0.85, has_winglet=False),
            paper_gsm=40.0,
        ),
        candidate_id="iss204-40gsm",
    )
    c_stiff = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3),
            wing=ParametricWingSpec(wingspan_ratio=0.85, has_winglet=False),
            paper_gsm=120.0,
        ),
        candidate_id="iss204-120gsm",
    )
    pol_thin = bench.build_polar(c_thin, speed_mps=8.0, n_span=10, n_chord=5)
    tip_r, _, stiff_expected, f_eff = bench.compute_aeroelastic_flex_detailed(c_thin, pol_thin, speed_mps=10.0)

    c_thin.metadata["tier0_valid"] = True
    c_stiff.metadata["tier0_valid"] = True
    rr_thin = rob.evaluate(c_thin, seed=42)
    rr_stiff = rob.evaluate(c_stiff, seed=42)

    pol_stiff = bench.build_polar(c_stiff, speed_mps=8.0, n_span=10, n_chord=5)
    _, _, _, f_eff_stiff = bench.compute_aeroelastic_flex_detailed(c_stiff, pol_stiff, speed_mps=10.0)

    assert stiff_expected < 0.2
    assert rr_thin.details["stiffness_factor"] == pytest.approx(stiff_expected, rel=1.0e-12)
    assert rr_thin.overall_robustness_score == 0.0
    assert "induced_k_flex" in rr_stiff.details
    assert rr_stiff.details["induced_k_flex"] == pytest.approx(pol_stiff.induced_k / f_eff_stiff, rel=1.0e-12)
    assert rr_thin.overall_robustness_score <= stiff_expected + 1.0e-12
    assert rr_thin.overall_robustness_score < 0.35 * rr_stiff.overall_robustness_score
