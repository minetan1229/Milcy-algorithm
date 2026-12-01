"""Regression tests for Iteration 2 origami continuity, A4 width bound, and active CFD alignment."""

from __future__ import annotations

import math

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler


def test_compiler_keeps_wingspan_within_a4_width_at_large_nose_length_ratio() -> None:
    """High nose_length_ratio must not blow up folded wingspan beyond A4 short edge (210mm)."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.42, nose_ballast_g=1.0),
        wing=ParametricWingSpec(wingspan_ratio=0.80, dihedral_deg=4.0, elevon_left_deg=3.0, elevon_right_deg=3.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="a4-width-guard")
    assert cand.geometry is not None
    assert cand.geometry.wingspan_m <= 0.212


def test_elevon_crease_includes_winglet_group_to_prevent_tip_tear() -> None:
    """Elevon fold must stay strictly inboard of active winglet to preserve developability (no 90-deg tear)."""
    compiler = ParametricOrigamiCompiler()
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=6.0, elevon_right_deg=6.0),
    )
    steps = compiler.compile_steps(cfg)
    wl_l = next((s for s in steps if s.label == "winglet_l"), None)
    wl_r = next((s for s in steps if s.label == "winglet_r"), None)
    assert wl_l is not None and wl_r is not None, "Active winglet must not be silently dropped"
    elev_steps = [s for s in steps if s.label in ("elevon_l", "elevon_r")]
    assert len(elev_steps) == 2
    for s in elev_steps:
        if s.label == "elevon_l":
            assert "winglet_l" not in s.group
            assert s.crease_line[0][0] >= wl_l.crease_line[0][0] - 1.0e-9
        else:
            assert "winglet_r" not in s.group
            assert s.crease_line[1][0] <= wl_r.crease_line[0][0] + 1.0e-9


def test_calibration_predict_point_includes_polhamus_vortex_drag() -> None:
    """Calibration forward model must include Polhamus vortex drag matching flight_6dof.py."""
    pt = CFDCalibrationPoint(
        candidate_id="vort-01",
        ar=1.0,
        speed_mps=8.0,
        alpha_deg=10.0,
        vlm_cl=0.25,
        vlm_cd=0.025,
        vlm_cm=-0.02,
        cfd_cl=0.30,
        cfd_cd=0.06,
        cfd_cm=-0.03,
    )
    p0 = CFDCalibrationProfile(polhamus_kv=0.0)
    p1 = CFDCalibrationProfile(polhamus_kv=1.8)
    _, cd0, _ = _predict_point(pt, p0)
    _, cd1, _ = _predict_point(pt, p1)
    assert cd1 > cd0 + 0.003
    assert math.isfinite(cd1)


def test_stage4_robustness_no_stiffness_double_penalty_and_realistic_asymmetry() -> None:
    """Well-trimmed stable glider must achieve meaningful Stage 4 robustness without double stiffness penalty."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    ev = RobustnessEvaluator(benchmark=bench, n_span=12, n_chord=6)
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.62, nose_length_ratio=0.28, nose_ballast_g=1.2),
            wing=ParametricWingSpec(wingspan_ratio=0.76, dihedral_deg=4.5, elevon_left_deg=4.0, elevon_right_deg=4.0),
        ),
        candidate_id="rob-cal-01",
    )
    rep = ev.evaluate(cand, seed=42)
    assert rep.overall_robustness_score > 0.35
    # Un-inflated VLM swept panel area yields realistic low-AR roll damping (cl_p ~ -0.19)
    assert rep.details["fold_asymmetry_score"] > 0.10
