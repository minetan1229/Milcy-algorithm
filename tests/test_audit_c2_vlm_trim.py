"""Regression tests for Cluster 02 audit tickets (T-04 VLM, T-05 Trim, T-06 Mutation)."""

from __future__ import annotations

import math

import numpy as np

from milcy.aero.vlm import VLMPanel, VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.genome import fold_genome


def test_t04_vlm_empty_panels_and_degenerate_core_eps_no_nan() -> None:
    solver = VLMSolver(device="cpu", core_eps=0.0)
    a_zero = np.zeros((2, 3), dtype=float)
    b_zero = np.zeros((2, 3), dtype=float)
    assert solver._effective_core_eps(a_zero, b_zero) >= 1.0e-12

    res_single = solver.solve_alpha(
        panels=[],
        aic=None,
        alpha_deg=4.0,
        speed_mps=8.0,
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.02,
        ref_chord_m=0.15,
        ref_span_m=0.20,
    )
    assert res_single == (0.0, 0.0, 0.0, 0.0, 0.0)

    res_batch = solver.solve_alphas_batch(
        panels=[],
        aic=None,
        alphas_deg=[-2.0, 2.0, 6.0],
        speed_mps=8.0,
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.02,
        ref_chord_m=0.15,
        ref_span_m=0.20,
    )
    assert res_batch == ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    # Degenerate zero-length bound vortex panel must not yield NaN
    degen_panel = VLMPanel(
        collocation=np.array([0.0, 0.0, 0.0]),
        bound_a=np.array([0.0, 0.0, 0.0]),
        bound_b=np.array([0.0, 0.0, 0.0]),
        normal=np.array([0.0, 1.0, 0.0]),
        area=1.0e-4,
        chord=0.01,
    )
    cl, cdi, cm, roll, yaw = solver.solve_alpha(
        panels=[degen_panel],
        aic=None,
        alpha_deg=4.0,
        speed_mps=8.0,
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.02,
        ref_chord_m=0.15,
        ref_span_m=0.20,
    )
    assert all(math.isfinite(v) for v in (cl, cdi, cm, roll, yaw))


def test_t04_solve_alphas_batch_small_ref_clamps_match_solve_alpha() -> None:
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t04-clamp")
    folded = fold_genome(cand.raw_genome, paper_gsm=80.0)
    panels = extract_vlm_panels_from_faces(folded.faces, elevon_deg=0.0, n_span=6, n_chord=3)
    solver = VLMSolver(device="cpu")
    aic = solver._build_aic(panels)
    wmat = solver._build_wake_matrix(panels)

    # Tiny reference scales that expose 1e-4/1e-3 vs 1e-12/1e-9 mismatch
    s_ref, c_ref, b_ref = 1.0e-6, 1.0e-5, 1.0e-5
    single = solver.solve_alpha(
        panels=panels, aic=aic, alpha_deg=4.0, speed_mps=8.0,
        cg_m=cand.geometry.cg_m, ref_area_m2=s_ref, ref_chord_m=c_ref, ref_span_m=b_ref, wake_mat=wmat,
    )
    batch = solver.solve_alphas_batch(
        panels=panels, aic=aic, alphas_deg=[4.0], speed_mps=8.0,
        cg_m=cand.geometry.cg_m, ref_area_m2=s_ref, ref_chord_m=c_ref, ref_span_m=b_ref, wake_mat=wmat,
    )
    for s_val, b_list in zip(single, batch):
        assert math.isclose(s_val, b_list[0], rel_tol=1.0e-11, abs_tol=1.0e-11)
