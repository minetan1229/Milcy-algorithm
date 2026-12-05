"""Regression tests for ISS-203: dimensionless VLM core_eps, Buckingham-Pi scale invariance, and h-convergence."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from milcy.aero.vlm import VLMPanel, VLMSolver, extract_vlm_panels_from_faces


@dataclass
class _DummyFace:
    poly3d: list[list[float]]
    group: str = "wing"


def _scale_panels(panels: list[VLMPanel], scale: float) -> list[VLMPanel]:
    return [
        replace(
            p,
            collocation=p.collocation * scale,
            bound_a=p.bound_a * scale,
            bound_b=p.bound_b * scale,
            normal=p.normal.copy(),
            area=p.area * (scale * scale),
            chord=p.chord * scale,
        )
        for p in panels
    ]


def test_vlm_buckingham_pi_scale_invariance_across_two_decades() -> None:
    """Inviscid VLM coefficients (CL, CDi, Cm, e_trefftz) must be strictly invariant across 0.1x, 1.0x, 10.0x."""
    solver = VLMSolver(device="cpu")
    b0, c0 = 0.06, 0.25
    ar = b0 / c0
    hs, hc = 0.5 * b0, 0.5 * c0
    faces0 = [
        _DummyFace([[hc, 0.0, -hs], [hc, 0.0, 0.0], [-hc, 0.0, 0.0], [-hc, 0.0, -hs]]),
        _DummyFace([[hc, 0.0, 0.0], [hc, 0.0, hs], [-hc, 0.0, hs], [-hc, 0.0, 0.0]]),
    ]
    base_panels = extract_vlm_panels_from_faces(faces0, n_span=12, n_chord=6)

    results: dict[float, tuple[float, float, float, float]] = {}
    for scale in (0.1, 1.0, 10.0):
        panels = _scale_panels(base_panels, scale)
        b, c = b0 * scale, c0 * scale
        s = b * c
        aic = solver._build_aic(panels)
        wake = solver._build_wake_matrix(panels)
        cl, cdi, cm, _, _ = solver.solve_alpha(
            panels, aic, 5.0, 10.0, (0.0, 0.0, 0.0), s, c, ref_span_m=b, wake_mat=wake
        )
        e_trefftz = (cl * cl) / (math.pi * ar * cdi)
        results[scale] = (cl, cdi, cm, e_trefftz)

    ref_cl, ref_cdi, ref_cm, ref_e = results[1.0]
    for scale in (0.1, 10.0):
        cl, cdi, cm, e_t = results[scale]
        assert abs(cl - ref_cl) < 1.0e-12, f"scale={scale}x CL drift: {cl} vs {ref_cl}"
        assert abs(cdi - ref_cdi) < 1.0e-12, f"scale={scale}x CDi drift: {cdi} vs {ref_cdi}"
        assert abs(cm - ref_cm) < 1.0e-12, f"scale={scale}x Cm drift: {cm} vs {ref_cm}"
        assert abs(e_t - ref_e) < 1.0e-12, f"scale={scale}x e_trefftz drift: {e_t} vs {ref_e}"


def test_vlm_h_refinement_convergence_on_narrow_dart() -> None:
    """Refining mesh from 6x3 to 30x15 on a narrow 6cm dart must converge smoothly without e_trefftz collapse."""
    solver = VLMSolver(device="cpu")
    b, c = 0.06, 0.25
    s, ar, hs, hc = b * c, b / c, 0.5 * b, 0.5 * c
    faces = [
        _DummyFace([[hc, 0.0, -hs], [hc, 0.0, 0.0], [-hc, 0.0, 0.0], [-hc, 0.0, -hs]]),
        _DummyFace([[hc, 0.0, 0.0], [hc, 0.0, hs], [-hc, 0.0, hs], [-hc, 0.0, 0.0]]),
    ]

    e_vals: list[float] = []
    cl_vals: list[float] = []
    for ns, nc in ((6, 3), (12, 6), (20, 10), (30, 15)):
        panels = extract_vlm_panels_from_faces(faces, n_span=ns, n_chord=nc)
        aic = solver._build_aic(panels)
        wake = solver._build_wake_matrix(panels)
        cl, cdi, _, _, _ = solver.solve_alpha(
            panels, aic, 5.0, 10.0, (0.0, 0.0, 0.0), s, c, ref_span_m=b, wake_mat=wake
        )
        e_t = (cl * cl) / (math.pi * ar * cdi)
        assert cdi > 0.0
        assert 0.85 <= e_t <= 1.01, f"{ns}x{nc}: e_trefftz={e_t:.4f} diverged out of physical bounds"
        e_vals.append(e_t)
        cl_vals.append(cl)

    # Fine-mesh CL difference (20x10 -> 30x15) must be smaller than coarse-mesh difference (6x3 -> 12x6)
    assert abs(cl_vals[3] - cl_vals[2]) < abs(cl_vals[1] - cl_vals[0])


def test_trefftz_induced_drag_remains_positive_with_mixed_winglet_spans() -> None:
    """Scalar median-span core_eps must preserve Trefftz positive-definiteness (CDi > 0) with mixed panel sizes."""
    solver = VLMSolver(device="cpu")
    hs, hc, h_wl = 0.10, 0.05, 0.04
    faces = [
        _DummyFace([[hc, 0.0, -hs], [hc, 0.0, 0.0], [-hc, 0.0, 0.0], [-hc, 0.0, -hs]], "wing_l"),
        _DummyFace([[hc, 0.0, 0.0], [hc, 0.0, hs], [-hc, 0.0, hs], [-hc, 0.0, 0.0]], "wing_r"),
        _DummyFace([[hc, 0.0, -hs], [hc, h_wl, -hs], [-hc, h_wl, -hs], [-hc, 0.0, -hs]], "winglet_l"),
        _DummyFace([[hc, 0.0, hs], [hc, h_wl, hs], [-hc, h_wl, hs], [-hc, 0.0, hs]], "winglet_r"),
    ]
    base_panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    cdi_by_scale: dict[float, float] = {}
    for scale in (0.1, 1.0, 10.0):
        panels = _scale_panels(base_panels, scale)
        aic = solver._build_aic(panels)
        wake = solver._build_wake_matrix(panels)
        cl, cdi, _, _, _ = solver.solve_alpha(
            panels, aic, 6.0, 8.0, (0.0, 0.0, 0.0), 0.02 * scale * scale, 0.10 * scale, ref_span_m=0.20 * scale, wake_mat=wake
        )
        assert cl > 0.0 and cdi > 0.0
        cdi_by_scale[scale] = cdi
    assert abs(cdi_by_scale[0.1] - cdi_by_scale[1.0]) < 1.0e-12
    assert abs(cdi_by_scale[10.0] - cdi_by_scale[1.0]) < 1.0e-12
