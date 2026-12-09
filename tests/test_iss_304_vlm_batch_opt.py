"""Regression tests for ISS-304: batched VLM triangulation, 4-alpha LU/Trefftz, and multi-speed 12x6 parity."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, _triangulate_faces, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


def test_triangulate_faces_matches_1d_cross_and_respects_skip_winglet() -> None:
    """_triangulate_faces must match per-triangle 1D np.cross to < 1e-15 and honor skip_winglet."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=60.0)),
        candidate_id="iss304-tri",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]

    for skip_wl in (False, True):
        tris, n_vec, n_mag = _triangulate_faces(faces, skip_winglet=skip_wl)
        ref_tris, ref_n, ref_mag = [], [], []
        for f in faces:
            if skip_wl and str(getattr(f, "group", "")).startswith("winglet"):
                continue
            poly = getattr(f, "poly3d", None)
            if not poly or len(poly) < 3:
                continue
            arr = np.asarray(poly, dtype=float)
            for k in range(1, len(arr) - 1):
                t = np.vstack([arr[0], arr[k], arr[k + 1]])
                nv = np.cross(t[1] - t[0], t[2] - t[0])
                ref_tris.append(t)
                ref_n.append(nv)
                ref_mag.append(float(np.linalg.norm(nv)))
        assert len(tris) == len(ref_tris)
        assert float(np.max(np.abs(tris - np.asarray(ref_tris)))) < 1.0e-15
        assert float(np.max(np.abs(n_vec - np.asarray(ref_n)))) < 1.0e-15
        assert float(np.max(np.abs(n_mag - np.asarray(ref_mag)))) < 1.0e-15


def test_evaluate_mesh_multi_speed_exact_parity_including_cn_r_clip_regime() -> None:
    """evaluate_mesh_multi_speed must match independent evaluate_mesh calls to < 1e-12 even at cn_r=-0.50 clip."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, nose_ballast_g=1.2),
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=85.0, dihedral_deg=8.0),
        ),
        candidate_id="iss304-ms",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    # Test both nominal calibration and boosted cn_r_base that forces cn_r saturation at -0.50
    base_solver = VLMSolver(device="cpu")
    clip_cal = replace(base_solver.calibration, cn_r_base=-2.5)
    for solver in (base_solver, VLMSolver(device="cpu", calibration=clip_cal)):
        p_low, p_mid = solver.evaluate_mesh_multi_speed(
            faces=faces, cg_m=g.cg_m, ref_area_m2=g.planform_area_m2,
            ref_chord_m=g.chord_m, ref_span_m=g.wingspan_m,
            speeds=(6.0, 10.0), dihedral_deg=8.0, n_span=12, n_chord=6,
        )
        ref_low = solver.evaluate_mesh(
            faces=faces, cg_m=g.cg_m, ref_area_m2=g.planform_area_m2,
            ref_chord_m=g.chord_m, ref_span_m=g.wingspan_m,
            speed_mps=6.0, dihedral_deg=8.0, n_span=12, n_chord=6,
        )
        ref_mid = solver.evaluate_mesh(
            faces=faces, cg_m=g.cg_m, ref_area_m2=g.planform_area_m2,
            ref_chord_m=g.chord_m, ref_span_m=g.wingspan_m,
            speed_mps=10.0, dihedral_deg=8.0, n_span=12, n_chord=6,
        )
        for got, ref in ((p_low, ref_low), (p_mid, ref_mid)):
            d_got, d_ref = asdict(got), asdict(ref)
            for k, v in d_got.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    assert abs(float(v) - float(d_ref[k])) < 1.0e-12, f"Mismatch on {k}: {v} vs {d_ref[k]}"
                else:
                    assert v == d_ref[k]


def test_batched_4alpha_solve_matches_single_solve_alpha_to_machine_precision() -> None:
    """Batched 4-alpha LU + precomputed Trefftz in evaluate_mesh must match 4 individual solve_alpha calls."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="iss304-4a")
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    aic = solver._build_aic(panels)
    wake = solver._build_wake_matrix(panels)

    alphas = [-2.0, 2.0, 6.0, 10.0]
    cls_ref, cms_ref = [], []
    for a in alphas:
        cl, _, cm, _, _ = solver.solve_alpha(
            panels, aic, a, 8.0, g.cg_m, g.planform_area_m2, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake
        )
        cls_ref.append(cl)
        cms_ref.append(cm)

    pol = solver.evaluate_mesh(
        faces=faces, cg_m=g.cg_m, ref_area_m2=g.planform_area_m2,
        ref_chord_m=g.chord_m, ref_span_m=g.wingspan_m, speed_mps=8.0, n_span=10, n_chord=5,
    )
    import math
    import numpy as np
    from milcy.aero.aero_model import low_ar_cl_scale

    alphas_rad = np.radians(alphas)
    cl_slope_ref, cl0_ref = np.polyfit(alphas_rad, cls_ref, 1)
    cm_slope_ref, cm0_ref = np.polyfit(alphas_rad, cms_ref, 1)
    ar_safe = max((g.wingspan_m ** 2) / max(g.planform_area_m2, 1e-4), 0.2)
    cal = solver.calibration
    cl_scale = low_ar_cl_scale(ar_safe, cal.low_ar_cl_alpha_blend)
    expected_cl_alpha = float(np.clip(cl_slope_ref * cl_scale, 0.3, 2.0 * math.pi))
    expected_cl0 = float(cl0_ref) * cl_scale + float(cal.cl0_bias)
    expected_cm_alpha = float(np.clip(cm_slope_ref * cl_scale + cal.x_ac_shift_c * expected_cl_alpha, -3.0, 1.0))
    expected_cm0 = float(cm0_ref) * cl_scale + cal.cm0_bias + cal.x_ac_shift_c * expected_cl0
    np.testing.assert_allclose(
        [pol.cl_alpha, pol.cl0, pol.cm_alpha, pol.cm0],
        [expected_cl_alpha, expected_cl0, expected_cm_alpha, expected_cm0],
        rtol=1e-12,
        atol=1e-12,
    )
    # Verify high-fidelity benchmark also runs cleanly via single multi-speed VLM solve
    bench = DeterministicFlightBenchmark(device="cpu")
    res = bench.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    assert pol.valid and res.valid and res.composite_score >= 0.0
