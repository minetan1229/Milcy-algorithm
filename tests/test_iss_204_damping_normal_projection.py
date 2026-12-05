"""Regression tests for ISS-204: normal-projected strip-theory cm_q / cl_p damping."""

from __future__ import annotations

from dataclasses import dataclass

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter


@dataclass
class _DummyFace:
    poly3d: list[list[float]]
    group: str = "wing"


def _make_rect_wing_with_vertical_winglet(h_wl: float) -> list[_DummyFace]:
    hs, hc = 0.10, 0.05
    faces = [
        _DummyFace([[hc, 0.0, -hs], [hc, 0.0, 0.0], [-hc, 0.0, 0.0], [-hc, 0.0, -hs]], "wing_l"),
        _DummyFace([[hc, 0.0, 0.0], [hc, 0.0, hs], [-hc, 0.0, hs], [-hc, 0.0, 0.0]], "wing_r"),
    ]
    if h_wl > 0.0:
        faces += [
            _DummyFace([[hc, 0.0, -hs], [hc, h_wl, -hs], [-hc, h_wl, -hs], [-hc, 0.0, -hs]], "winglet_l"),
            _DummyFace([[hc, 0.0, hs], [hc, h_wl, hs], [-hc, h_wl, hs], [-hc, 0.0, hs]], "winglet_r"),
        ]
    return faces


def test_flat_wing_normal_projection_matches_legacy_strip_integral() -> None:
    """For a flat horizontal wing (n=(0,1,0)), normal-projected arms must equal raw dx^2 and dz^2."""
    faces = _make_rect_wing_with_vertical_winglet(0.0)
    panels = extract_vlm_panels_from_faces(faces, n_span=10, n_chord=5)
    assert len(panels) > 0

    x_raw = sum(p.area * float(p.collocation[0]) ** 2 for p in panels)
    z_raw = sum(p.area * float(p.collocation[2]) ** 2 for p in panels)
    x_proj = sum(
        p.area * (float(p.collocation[0]) * float(p.normal[1]) - float(p.collocation[1]) * float(p.normal[0])) ** 2
        for p in panels
    )
    z_proj = sum(
        p.area * (float(p.collocation[2]) * float(p.normal[1]) - float(p.collocation[1]) * float(p.normal[2])) ** 2
        for p in panels
    )
    assert abs(x_proj - x_raw) < 1.0e-12
    assert abs(z_proj - z_raw) < 1.0e-12


def test_vertical_winglet_zero_pitch_damping_and_no_span_arm_roll_inflation() -> None:
    """90-deg vertical winglets (n_y=0, n_x=0) must contribute 0 to pitch arm and only dy^2 (not dz^2) to roll arm."""
    solver = VLMSolver(device="cpu")
    faces_flat = _make_rect_wing_with_vertical_winglet(0.0)
    faces_wl = _make_rect_wing_with_vertical_winglet(0.05)

    pol_flat = solver.evaluate_mesh(
        faces_flat, cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.10, ref_span_m=0.20, n_span=10, n_chord=5
    )
    pol_wl = solver.evaluate_mesh(
        faces_wl, cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.02, ref_chord_m=0.10, ref_span_m=0.20, n_span=10, n_chord=5
    )

    # Both damping derivatives must remain negative (physically stabilizing)
    assert pol_flat.cm_q < 0.0 and pol_wl.cm_q < 0.0
    assert pol_flat.cl_p < 0.0 and pol_wl.cl_p < 0.0

    # Vertical winglet must not saturate cl_p at -0.80 clamp or inflate cm_q by 1.5x
    assert pol_wl.cl_p > -0.65, f"Vertical winglet inflated cl_p to {pol_wl.cl_p:.4f}"
    # Pitch damping difference arises only from cl_alpha change (endplate effect), not spurious x_arm_sq inflation
    cm_q_ratio = abs(pol_wl.cm_q) / abs(pol_flat.cm_q)
    cl_alpha_ratio = pol_wl.cl_alpha / pol_flat.cl_alpha
    assert cm_q_ratio <= cl_alpha_ratio * 1.05, (
        f"Vertical winglet inflated cm_q ratio ({cm_q_ratio:.3f}) beyond cl_alpha ratio ({cl_alpha_ratio:.3f})"
    )


def test_vertical_winglet_height_arm_dy_contributes_to_roll_damping() -> None:
    """Full cross-product (dz*ny - dy*nz)^2 must include vertical height arm dy^2 for 90-deg winglets."""
    faces_wl = _make_rect_wing_with_vertical_winglet(0.05)
    panels = extract_vlm_panels_from_faces(faces_wl, n_span=10, n_chord=5)
    wl_panels = [p for p in panels if abs(float(p.normal[1])) < 0.1]
    assert len(wl_panels) > 0

    # Pure ny^2 projection would give ~0 for vertical winglets; exact cross-product gives dy^2 > 0
    z_ny2 = sum(p.area * (float(p.normal[1]) ** 2) * (float(p.collocation[2]) ** 2) for p in wl_panels)
    z_exact = sum(
        p.area * (float(p.collocation[2]) * float(p.normal[1]) - float(p.collocation[1]) * float(p.normal[2])) ** 2
        for p in wl_panels
    )
    x_exact = sum(
        p.area * (float(p.collocation[0]) * float(p.normal[1]) - float(p.collocation[1]) * float(p.normal[0])) ** 2
        for p in wl_panels
    )
    assert z_ny2 < 1.0e-12
    assert z_exact > 1.0e-7, "Vertical winglet height arm dy^2 must contribute positively to roll damping"
    assert x_exact < 1.0e-12, "Vertical winglet must contribute zero to pitch damping arm"


def test_origami_90deg_winglet_does_not_overestimate_damping() -> None:
    """On folded A4 origami airframes, 90-deg winglets must not inflate cl_p above clean wing baseline."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(device="cpu")

    cand_no_wl = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=0.0)),
        candidate_id="iss204-no-wl",
    )
    cand_45 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=45.0)),
        candidate_id="iss204-wl45",
    )
    cand_90 = adapter.compile_candidate(
        ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=True, winglet_angle_deg=90.0)),
        candidate_id="iss204-wl90",
    )

    pol_no_wl = bench.build_polar(cand_no_wl, speed_mps=8.0)
    pol_45 = bench.build_polar(cand_45, speed_mps=8.0)
    pol_90 = bench.build_polar(cand_90, speed_mps=8.0)

    # All damping derivatives remain negative (stabilizing)
    for pol in (pol_no_wl, pol_45, pol_90):
        assert pol.cm_q < 0.0
        assert pol.cl_p < 0.0
        assert pol.cm_alpha_dot < 0.0

    # Folding wingtips up to 90 deg reduces horizontal wing span, so |cl_p| must not exceed 1.15x no-wl
    # (Before ISS-204, 90-deg winglet inflated |cl_p| from 0.1962 to 0.2873 = 1.46x!)
    assert abs(pol_90.cl_p) < abs(pol_no_wl.cl_p) * 1.15, (
        f"90-deg winglet inflated |cl_p| to {abs(pol_90.cl_p):.4f} vs no-wl {abs(pol_no_wl.cl_p):.4f}"
    )
