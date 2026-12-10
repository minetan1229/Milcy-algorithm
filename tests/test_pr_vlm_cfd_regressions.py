"""Regression tests for PR VLM optimization, Z-translation invariance, CFD calibration validation, and tools."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


@dataclass
class _ShiftedFace:
    poly3d: list[list[float]]
    group: str = "wing"


def _translate_faces(faces, dz: float):
    shifted = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly:
            continue
        shifted.append(
            _ShiftedFace(
                poly3d=[[float(p[0]), float(p[1]), float(p[2]) + dz] for p in poly],
                group=str(getattr(f, "group", "wing")),
            )
        )
    return shifted


def test_vlm_z_translation_invariance_half_meter() -> None:
    """Translating mesh + CG by (0, 0, +0.5 m) must preserve cl0/cl_alpha/cm0/cn_beta/cy_beta to < 1e-12."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(
            wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=70.0, dihedral_deg=6.0)
        ),
        candidate_id="pr-z-inv",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    dz = 0.5
    faces_shifted = _translate_faces(faces, dz=dz)
    cg_shifted = (g.cg_m[0], g.cg_m[1], g.cg_m[2] + dz)

    solver = VLMSolver(device="cpu")
    p0 = solver.evaluate_mesh(
        faces=faces,
        cg_m=g.cg_m,
        ref_area_m2=g.planform_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        dihedral_deg=6.0,
        n_span=10,
        n_chord=5,
    )
    p1 = solver.evaluate_mesh(
        faces=faces_shifted,
        cg_m=cg_shifted,
        ref_area_m2=g.planform_area_m2,
        ref_chord_m=g.chord_m,
        ref_span_m=g.wingspan_m,
        dihedral_deg=6.0,
        n_span=10,
        n_chord=5,
    )
    assert p0.valid and p1.valid
    assert p0.panel_count == p1.panel_count
    for field in ("cl0", "cl_alpha", "cm0", "cm_alpha", "cd0", "induced_k", "cn_beta", "cy_beta", "cl_beta", "cm_q", "cl_p", "cn_r"):
        v0 = float(getattr(p0, field))
        v1 = float(getattr(p1, field))
        assert abs(v0 - v1) < 1.0e-12, f"Z-translation drift on {field}: {v0} vs {v1}"


def test_vlm_aic_wake_lossless_and_batch_matches_single_alpha() -> None:
    """Optimized AIC/wake matrices must match reference Biot-Savart and solve_alpha vs solve_alphas_batch to < 1e-13."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=60.0)),
        candidate_id="pr-aic-parity",
    )
    faces = cand._folded_cache[1].faces  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None

    solver = VLMSolver(device="cpu")
    panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    pts = np.stack([p.collocation for p in panels], axis=0)
    a = np.stack([p.bound_a for p in panels], axis=0)
    b = np.stack([p.bound_b for p in panels], axis=0)
    eps = solver._effective_core_eps(a, b)
    eps2 = eps * eps

    # Reference Biot-Savart using np.cross
    P = pts[:, None, :]
    A = a[None, :, :]
    B = b[None, :, :]
    r1 = P - A
    r2 = P - B
    r0 = B - A
    cross = np.cross(r1, r2)
    cross_sq = np.sum(cross * cross, axis=-1, keepdims=True) + eps2 * np.sum(r0 * r0, axis=-1, keepdims=True)
    n1 = np.sqrt(np.sum(r1 * r1, axis=-1, keepdims=True) + eps2)
    n2 = np.sqrt(np.sum(r2 * r2, axis=-1, keepdims=True) + eps2)
    dot_term = np.sum(r0 * r1, axis=-1, keepdims=True) / n1 - np.sum(r0 * r2, axis=-1, keepdims=True) / n2
    ref_bound = (dot_term / (4.0 * math.pi * cross_sq)) * cross

    wake = np.array([-1.0, 0.0, 0.0], dtype=float)[None, None, :]
    def _ref_semi(origin):
        r = P - origin
        rn = np.sqrt(np.sum(r * r, axis=-1, keepdims=True) + eps2)
        cr = np.cross(wake, r)
        dw = np.sum(wake * r, axis=-1, keepdims=True)
        return cr / (4.0 * math.pi * (rn * (rn - dw) + eps2))
    ref_wake = _ref_semi(B) - _ref_semi(A)

    got_bound = solver._bound_vortex_tensor(pts, a, b, zero_diag=False)
    got_wake = solver._trailing_wake_tensor(pts, a, b, wake_dir=(-1.0, 0.0, 0.0))
    assert float(np.max(np.abs(got_bound - ref_bound))) < 1.0e-13
    assert float(np.max(np.abs(got_wake - ref_wake))) < 1.0e-13

    # solve_alpha vs solve_alphas_batch parity (< 1e-13)
    aic = solver._build_aic(panels)
    wake_mat = solver._build_wake_matrix(panels)
    alphas = [-2.0, 2.0, 6.0, 10.0]
    b_cls, b_cdis, b_cms, b_rolls, b_yaws = solver.solve_alphas_batch(
        panels, aic, alphas, 8.0, g.cg_m, g.planform_area_m2, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake_mat
    )
    for idx, alpha in enumerate(alphas):
        s_cl, s_cdi, s_cm, s_roll, s_yaw = solver.solve_alpha(
            panels, aic, alpha, 8.0, g.cg_m, g.planform_area_m2, g.chord_m, ref_span_m=g.wingspan_m, wake_mat=wake_mat
        )
        assert abs(b_cls[idx] - s_cl) < 1.0e-13
        assert abs(b_cdis[idx] - s_cdi) < 1.0e-13
        assert abs(b_cms[idx] - s_cm) < 1.0e-13
        assert abs(b_rolls[idx] - s_roll) < 1.0e-13
        assert abs(b_yaws[idx] - s_yaw) < 1.0e-13

    # Speed sanity measurement (12x6 AIC + wake build must stay fast)
    panels_12x6 = extract_vlm_panels_from_faces(faces, n_span=12, n_chord=6)
    t0 = time.perf_counter()
    for _ in range(5):
        solver._build_aic(panels_12x6)
        solver._build_wake_matrix(panels_12x6)
    avg_ms = (time.perf_counter() - t0) / 5.0 * 1000.0
    assert avg_ms < 50.0, f"12x6 AIC+wake unexpectedly slow: {avg_ms:.2f}ms"


def test_cfd_calibration_profile_rejects_unphysical_and_malformed_values(tmp_path) -> None:
    """CFDCalibrationProfile and load_calibration_profile must raise ValueError on invalid inputs."""
    import pytest

    from milcy.cfd.calibration import CFDCalibrationProfile, load_calibration_profile

    # Valid default and repo config must load cleanly
    assert CFDCalibrationProfile().cm_q_base < 0.0
    assert load_calibration_profile().oswald_efficiency_cap > 0.0

    # Missing file keeps default fallback
    assert load_calibration_profile(tmp_path / "does_not_exist.json") == CFDCalibrationProfile()

    # Unphysical bounds, NaN, bool, and string values must raise ValueError
    invalid_kwargs = [
        {"cd0_form_offset": -10.0},
        {"cm_q_base": 100.0},
        {"cl_p_base": 0.0},
        {"cn_r_base": 0.5},
        {"oswald_efficiency_cap": -5.0},
        {"cd0_re_ref": 0.0},
        {"polhamus_kv": -0.1},
        {"polhamus_kv": float("nan")},
        {"cd0_form_offset": float("inf")},
        {"polhamus_kv": True},
        {"cd0_form_offset": "0.02"},
    ]
    for kw in invalid_kwargs:
        with pytest.raises(ValueError):
            CFDCalibrationProfile(**kw)  # type: ignore[arg-type]

    # Malformed non-dict JSON must raise ValueError instead of silent fallback
    bad_json = tmp_path / "bad_cal.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibration_profile(bad_json)
