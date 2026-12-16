"""Regression tests for Issue #174: geometry-derived Polhamus vortex pitch-moment arm."""

from __future__ import annotations

import math

from milcy.aero.vlm import VLMSolver
from milcy.cfd.calibration import CFDCalibrationPoint, CFDCalibrationProfile, _predict_point
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def _solve_polar(
    cfg: ParametricOrigamiConfig,
    cg_dx: float = 0.0,
    n_span: int = 8,
    n_chord: int = 4,
):
    adapter = OrigamiAdapter()
    solver = VLMSolver(polhamus_cm_model="geometry")
    cand = adapter.compile_candidate(cfg, candidate_id="iss174_test")
    folded = fold_genome(cand.raw_genome)
    g = cand.geometry
    cg = (g.cg_m[0] + cg_dx, g.cg_m[1], g.cg_m[2])
    return solver.evaluate_mesh(
        faces=folded.faces,
        cg_m=cg,
        ref_area_m2=g.planform_area_m2 or g.wing_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        speed_mps=8.0,
        n_span=n_span,
        n_chord=n_chord,
    )


def test_polhamus_cm_coeff_is_geometry_derived_not_hardcoded() -> None:
    p_narrow = _solve_polar(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.35))
    )
    p_wide = _solve_polar(
        ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.75))
    )
    assert p_narrow.valid and p_wide.valid
    assert math.isfinite(p_narrow.polhamus_cm_coeff)
    assert math.isfinite(p_wide.polhamus_cm_coeff)
    assert -0.15 <= p_narrow.polhamus_cm_coeff <= 0.25
    assert -0.15 <= p_wide.polhamus_cm_coeff <= 0.25
    assert p_narrow.polhamus_cm_coeff > 0.0
    assert p_wide.polhamus_cm_coeff > 0.0
    assert abs(p_narrow.polhamus_cm_coeff - 0.08) > 1.0e-3
    assert abs(p_narrow.polhamus_cm_coeff - p_wide.polhamus_cm_coeff) > 1.0e-3


def test_polhamus_cm_coeff_is_nearly_invariant_to_cg_shift() -> None:
    cfg = ParametricOrigamiConfig()
    p_base = _solve_polar(cfg, cg_dx=0.0)
    p_shifted = _solve_polar(cfg, cg_dx=0.02)
    assert p_base.valid and p_shifted.valid
    assert abs(p_base.polhamus_cm_coeff - p_shifted.polhamus_cm_coeff) < 2.0e-3


def test_polhamus_cm_coeff_grid_convergence_across_panel_resolution() -> None:
    cfg = ParametricOrigamiConfig()
    p_coarse = _solve_polar(cfg, n_span=8, n_chord=4)
    p_fine = _solve_polar(cfg, n_span=12, n_chord=6)
    assert p_coarse.valid and p_fine.valid
    # True panel leading edge (+0.25 * chord) keeps grid-resolution drift minimal
    assert abs(p_coarse.polhamus_cm_coeff - p_fine.polhamus_cm_coeff) < 5.0e-3


def test_calibration_predict_point_uses_vlm_polhamus_cm_coeff() -> None:
    prof = CFDCalibrationProfile()
    base_kwargs = dict(
        candidate_id="iss174_cal",
        alpha_deg=12.0,
        speed_mps=8.0,
        reynolds=1.4e5,
        ar=1.0,
        vlm_cl=0.40,
        vlm_cd=0.06,
        vlm_cm=-0.04,
        cfd_cl=0.42,
        cfd_cd=0.07,
        cfd_cm=-0.03,
        vlm_x_ac_rel=-0.10,
    )
    _, _, cm_lo = _predict_point(CFDCalibrationPoint(**base_kwargs, vlm_polhamus_cm_coeff=0.02), prof)
    _, _, cm_hi = _predict_point(CFDCalibrationPoint(**base_kwargs, vlm_polhamus_cm_coeff=0.18), prof)
    assert cm_hi > cm_lo + 1.0e-3
