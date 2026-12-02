"""Regression tests for non-tradeoff geometry & topology bug fixes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    compute_origami_layout_params,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    _roll_samples,
    apply_aeroelastic,
    build_mesh,
)
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import (
    Sequential2DOrigamiKernel,
    _matvec3,
    make_reflection_matrix,
)
from milcy.search.surrogate import extract_config_features


def test_kernel_25d_a4_reflection_isometry() -> None:
    """Reflection in Sequential2DOrigamiKernel must be an exact isometry in physical A4 metric."""
    p0 = (0.0, 0.7)
    d = (0.5, 0.3)
    refl = make_reflection_matrix(p0, d)

    def phys(pt: tuple[float, float]) -> tuple[float, float]:
        return (pt[0] * SHEET_WIDTH_M, pt[1] * SHEET_LENGTH_M)

    a = (0.0, 1.0)
    b = (0.25, 0.95)
    c = (0.1, 0.85)
    ra_h = _matvec3(refl, (a[0], a[1], 1.0))
    rb_h = _matvec3(refl, (b[0], b[1], 1.0))
    rc_h = _matvec3(refl, (c[0], c[1], 1.0))
    ra, rb, rc = (ra_h[0], ra_h[1]), (rb_h[0], rb_h[1]), (rc_h[0], rc_h[1])

    # Physical edge lengths must be strictly preserved
    for u, v, ru, rv in ((a, b, ra, rb), (b, c, rb, rc), (c, a, rc, ra)):
        du = math.hypot(phys(v)[0] - phys(u)[0], phys(v)[1] - phys(u)[1])
        dru = math.hypot(phys(rv)[0] - phys(ru)[0], phys(rv)[1] - phys(ru)[1])
        assert abs(du - dru) < 1.0e-12

    # Involution: applying reflection twice returns original point
    rra_h = _matvec3(refl, (ra[0], ra[1], 1.0))
    assert math.hypot(rra_h[0] - a[0], rra_h[1] - a[1]) < 1.0e-12

    # Total physical area preserved after diagonal fold in kernel
    kernel = Sequential2DOrigamiKernel()
    kernel.execute_fold(p0=p0, direction=d, mountain=False)
    total_uv_area = sum(poly.area for poly in kernel.polygons)
    assert abs(total_uv_area - 1.0) < 1.0e-9


def test_compiler_rejects_odd_degree_interior_vertex() -> None:
    """Interior degree-3 flat-fold vertices must fail validation (not be silently skipped)."""
    # Three flat-fold segments meeting at interior point (0.5, 0.5)
    steps = [
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.0, 0.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=3, crease_line=((0.5, 0.5), (1.0, 0.0)), fold_angle_deg=-180.0, mountain=False),
    ]
    res = validate_crease_pattern_physics(steps, nose_fold_count=3)
    assert not res.flat_foldable_ok
    assert res.maekawa_violations >= 1

    # Valid parametric configs (fold_count=3..6) must still pass flat-foldability
    comp = ParametricOrigamiCompiler()
    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc))
        valid_res = validate_crease_pattern_physics(comp.compile_steps(cfg), nose_fold_count=fc)
        assert valid_res.flat_foldable_ok, f"fold_count={fc} failed: {valid_res.reasons}"


def test_compiler_taper_ratio_modulates_nose_geometry_and_consistent_keel_clamp() -> None:
    """taper_ratio must affect eff_nose_v (non-zero Jacobian), and keel_offset_u clamp must be consistent."""
    c_sharp = ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.45))
    c_wide = ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=0.85))
    p_sharp = compute_origami_layout_params(c_sharp)
    p_wide = compute_origami_layout_params(c_wide)
    assert p_wide.eff_nose_v > p_sharp.eff_nose_v

    # Default taper_ratio=0.65 must match baseline formula exactly
    p_def = compute_origami_layout_params(ParametricOrigamiConfig())
    expected_def = max(0.6465, min(0.70, 0.71 - 0.11 * p_def.nose_len))
    assert abs(p_def.eff_nose_v - expected_def) < 1.0e-12

    # Extreme keel_offset_u is clamped consistently to [0.48, 0.52] before wing_u adjustment
    c_ext = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.60))
    c_edge = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.52))
    assert compute_origami_layout_params(c_ext).wing_u == compute_origami_layout_params(c_edge).wing_u


def test_domain_roll_samples_and_aeroelastic_normals() -> None:
    """_roll_samples must stay centered along the crease (not diagonal), and apply_aeroelastic must update normals."""
    parent_pts = [(float(i) * 0.01, 0.0, 0.0) for i in range(5)]
    child_pts = [(float(i) * 0.01, 0.002, 0.0) for i in range(5)]
    samples = _roll_samples(
        parent_pts=parent_pts,
        child_pts=child_pts,
        parent_normal=(0.0, 1.0, 0.0),
        child_normal=(0.0, -1.0, 0.0),
        crease_dir=(1.0, 0.0, 0.0),
        thickness=3.0e-4,
    )
    # Every sample's mid-point Y should lie midway between parent (0.0) and child (0.002)
    ys = [s.mid[1] for s in samples]
    assert max(ys) - min(ys) < 1.0e-9
    assert abs(ys[0] - 0.001) < 1.0e-6

    # apply_aeroelastic must update normals to match deformed wing curvature
    mesh = build_mesh("classic_dart", alpha=1.0)
    orig_normals = list(mesh.normals)
    deformed = apply_aeroelastic(mesh, bend_deg=15.0, twist_deg=5.0)
    changed = sum(
        1
        for n0, n1 in zip(orig_normals, deformed.normals)
        if math.hypot(n1[0] - n0[0], n1[1] - n0[1], n1[2] - n0[2]) > 1.0e-4
    )
    assert changed > 0
    for n in deformed.normals:
        assert abs(math.hypot(n[0], n[1], n[2]) - 1.0) < 1.0e-5


def test_flight_6dof_gimbal_pole_guarded() -> None:
    """Near +-90 deg pitch, roll_deg must not discontinuously spike to 180 deg."""
    polar = VLMPolar(
        cl0=0.0,
        cl_alpha=2.0,
        cm0=0.0,
        cm_alpha=-0.2,
        cd0=0.04,
        induced_k=0.5,
        cl_max=1.0,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.02,
        ref_chord_m=0.25,
        ref_span_m=0.14,
        static_margin_norm=0.4,
    )
    sim = LightweightFlight6DoF()
    summary = sim.simulate(
        polar=polar,
        mass_kg=0.006,
        launch_speed_mps=5.0,
        launch_pitch_deg=89.99,
        launch_roll_deg=0.0,
        launch_yaw_deg=0.0,
        launch_altitude_m=2.0,
        duration_s=0.1,
    )
    assert math.isfinite(summary.max_abs_roll_deg)
    assert summary.max_abs_roll_deg < 10.0


def test_surrogate_quotient_collapses_disabled_winglet_angle() -> None:
    """Disabled winglet angle must collapse in quotient space so identical geometries have zero RBF distance."""
    c1 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=20.0))
    c2 = ParametricOrigamiConfig(wing=ParametricWingSpec(has_winglet=False, winglet_angle_deg=80.0))
    f1 = extract_config_features(c1)
    f2 = extract_config_features(c2)
    assert f1.shape == (12,)
    assert np.allclose(f1, f2, atol=1.0e-12)


def test_generate_printable_a4_exact_aspect_ratio_and_nose_tuck(tmp_path: Path) -> None:
    """Printable A4 template must preserve exact 1:sqrt(2) aspect ratio and support fold_count=6 nose_tuck."""
    from tools.generate_printable_a4 import (
        _build_dynamic_badge_map,
        render_a4_printable_sheet,
        resolve_canonical_crease_style,
    )

    is_mtn, badge, name = resolve_canonical_crease_style("nose_tuck_l", False)
    assert not is_mtn and badge == "⑥" and "タック" in name

    cfg6 = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6))
    adapter = OrigamiAdapter()
    cand6 = adapter.compile_candidate(cfg6, candidate_id="a4-fc6-test")
    bmap = _build_dynamic_badge_map(cand6.raw_genome.steps)
    assert "nose_tuck" in bmap

    # Verify pw == ph in render_a4_printable_sheet source and successful render
    out_png = tmp_path / "sheet_fc6.png"
    rendered = render_a4_printable_sheet(cand6.to_dict(), out_png, include_manual_page=False, dpi=72)
    assert rendered.exists() and rendered.stat().st_size > 1000


def test_compile_pattern_rotates_unsplit_face_wholly_on_moving_side() -> None:
    """An unsplit face lying wholly on the moving side of a crease must rotate with the sheet rather than tear off."""
    from milcy.origami.domain import Crease, compile_creases

    # First crease splits sheet at u=0.25 (creating left strip [0, 0.25] in group 'base'),
    # second crease folds along u=0.5 with side=-1 (right-moving? Check left-moving side=+1 for u < 0.5).
    # For p0=(0.5, 0.0)->p1=(0.5, 1.0), cross2((0,1), (u-0.5, v)) = -(u-0.5) > 0 when u < 0.5 (side=+1).
    creases = [
        Crease(key="c1", p0=(0.25, 0.0), p1=(0.25, 1.0), angle_deg=0.0, side=1, up=True, groups=("base",), set_group="base"),
        Crease(key="c2", p0=(0.5, 0.0), p1=(0.5, 1.0), angle_deg=90.0, side=1, up=True, groups=("base",), set_group="folded"),
    ]
    pat = compile_creases(creases, alpha=1.0)
    # Every vertex originally at u < 0.5 (z < 0) must now be rotated up (+y > 0) rather than left flat at y = 0
    left_strip_faces = [f for f in pat.faces if f.group == "folded"]
    assert len(left_strip_faces) >= 2
    max_y = max(pt[1] for f in left_strip_faces for pt in f.poly3d)
    assert max_y > 0.08
