"""Regression tests for Issue #177: 3D AIC rotational damping & tailless unsteady pitch lag."""

from __future__ import annotations

import math

import pytest

from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import CFDCalibrationProfile, calibrate_pitch_damping_from_forced_oscillation
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _eval(cfg: ParametricOrigamiConfig, damping_model: str = "vlm_3d", speed_mps: float = 8.0):
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="iss177-test", include_macro=False)
    folded = fold_genome(cand.raw_genome)
    g = cand.geometry
    solver = VLMSolver(damping_model=damping_model)
    return solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2 or g.wing_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=speed_mps,
    )


def test_iss177_3d_vlm_damping_signs_tailless_ratio_and_speed_invariance() -> None:
    cfg = ParametricOrigamiConfig()
    p8 = _eval(cfg, damping_model="vlm_3d", speed_mps=8.0)
    p12 = _eval(cfg, damping_model="vlm_3d", speed_mps=12.0)
    assert p8.valid and p12.valid
    # Restoring damping derivatives must be strictly negative
    assert -1.5 <= p8.cm_q < -0.05
    assert -0.80 <= p8.cl_p < -0.02
    assert p8.cm_alpha_dot < 0.0
    # Tailless unsteady lag |cm_alpha_dot| must be much smaller than tailed 0.35 * |cm_q|
    assert abs(p8.cm_alpha_dot) < 0.15 * abs(p8.cm_q)
    # Non-dimensional rotational derivatives must be speed-invariant in potential VLM
    assert math.isclose(p8.cm_q, p12.cm_q, rel_tol=1e-9)
    assert math.isclose(p8.cl_p, p12.cl_p, rel_tol=1e-9)
    assert math.isclose(p8.cm_alpha_dot, p12.cm_alpha_dot, rel_tol=1e-9)


def test_iss177_3d_vlm_damping_responds_to_winglet_and_rejects_invalid_model() -> None:
    p_flat = _eval(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False)), damping_model="vlm_3d")
    p_wl = _eval(ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=90.0)), damping_model="vlm_3d")
    assert p_flat.valid and p_wl.valid
    assert p_wl.cl_p < 0.0 and p_wl.cm_q < 0.0
    with pytest.raises(ValueError, match="Unsupported damping_model"):
        VLMSolver(damping_model="invalid_model")


def test_iss177_forced_oscillation_calibration_bridge() -> None:
    prof = CFDCalibrationProfile(cm_q_base=-0.95)
    updated = calibrate_pitch_damping_from_forced_oscillation(prof, cfd_cmq_total=-0.42, vlm_cmq_total=-0.35)
    assert math.isclose(updated.cm_q_base, -0.95 * (0.42 / 0.35), rel_tol=1e-9)
    with pytest.raises(ValueError):
        calibrate_pitch_damping_from_forced_oscillation(prof, cfd_cmq_total=+0.10, vlm_cmq_total=-0.35)
