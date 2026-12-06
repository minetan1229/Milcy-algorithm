"""Regression tests for ISS-102: 2.5D replay left-half miss, slit/dead-end detection, and Z-layer convention."""

from __future__ import annotations

import time

from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
from milcy.origami.compiler import ParametricOrigamiCompiler, validate_crease_pattern_physics
from milcy.origami.genome import FoldStep
from milcy.origami.kernel_25d import FoldedPolygon2D, Sequential2DOrigamiKernel, identity3


def test_iss102_rejects_isolated_slit_and_deadend_even_with_valid_vertex() -> None:
    """Isolated slits and degree-1 interior dead-end creases must be rejected even if a valid vertex exists."""
    valid_4 = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="v"),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (0.5, 0.5)), fold_angle_deg=180.0, mountain=True, label="h_l"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=False, label="h_r"),
    ]
    res_ok = validate_crease_pattern_physics(valid_4, paper_gsm=100.0, nose_fold_count=3, nose_length_ratio=0.4)
    assert res_ok.flat_foldable_ok is True

    slit = FoldStep(step_index=3, crease_line=((0.15, 0.15), (0.35, 0.35)), fold_angle_deg=180.0, mountain=True, label="slit")
    res_slit = validate_crease_pattern_physics(valid_4 + [slit], paper_gsm=100.0, nose_fold_count=3, nose_length_ratio=0.4)
    assert res_slit.flat_foldable_ok is False
    assert res_slit.maekawa_violations >= 2

    deadend = FoldStep(step_index=3, crease_line=((0.0, 0.8), (0.3, 0.8)), fold_angle_deg=180.0, mountain=False, label="deadend")
    res_de = validate_crease_pattern_physics(valid_4 + [deadend], paper_gsm=100.0, nose_fold_count=3, nose_length_ratio=0.4)
    assert res_de.flat_foldable_ok is False
    assert res_de.maekawa_violations >= 1


def test_iss102_kernel_25d_z_layer_stack_front_positive_convention() -> None:
    """In +z front-face convention, valley folds stack onto +z (>0) and mountain folds stack behind onto -z (<0)."""
    k_mtn = Sequential2DOrigamiKernel()
    k_mtn.execute_fold((0.5, 0.0), (0.0, 1.0), mountain=True)
    moved_mtn = [p.z_index for p in k_mtn.polygons if not p.face_up]
    assert moved_mtn and all(z < 0 for z in moved_mtn)

    k_val = Sequential2DOrigamiKernel()
    k_val.execute_fold((0.5, 0.0), (0.0, 1.0), mountain=False)
    moved_val = [p.z_index for p in k_val.polygons if not p.face_up]
    assert moved_val and all(z > 0 for z in moved_val)


def test_iss102_bilateral_25d_replay_canonical_configs_pass_fast() -> None:
    """Canonical fc=3..6 configs must pass flat-foldability audit fast (<5ms) without left-half misses."""
    comp = ParametricOrigamiCompiler()
    for fc in (3, 4, 5, 6):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.35))
        steps = comp.compile_steps(cfg)
        t0 = time.perf_counter()
        res = validate_crease_pattern_physics(steps, paper_gsm=100.0, nose_fold_count=fc, nose_length_ratio=0.35)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert res.flat_foldable_ok is True, f"fc={fc} rejected: {res.reasons}"
        assert dt_ms < 5.0, f"fc={fc} audit too slow: {dt_ms:.2f}ms"

    # Verify in-place symmetric split preserves both left and right halves for bilateral corner folds
    cfg4 = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=4))
    flat_steps = [s for s in comp.compile_steps(cfg4) if abs(s.fold_angle_deg) >= 170.0]
    k = Sequential2DOrigamiKernel()
    body = flat_steps[0]
    stay_v, move_v, _ = k.clip_polygon(k.polygons[0], body.crease_line[0], (0.0, 1.0))
    assert stay_v is not None and move_v is not None
    k.polygons = [
        FoldedPolygon2D(1, move_v, 0, True, identity3(), "body_l"),
        FoldedPolygon2D(2, stay_v, 0, True, identity3(), "body_r"),
    ]
    for label in ("corner_l", "corner_r"):
        st = next(s for s in flat_steps if s.label == label)
        du = st.crease_line[1][0] - st.crease_line[0][0]
        dv = st.crease_line[1][1] - st.crease_line[0][1]
        cuts = sum(1 for poly in k.polygons if k.clip_polygon(poly, st.crease_line[0], (du, dv))[2] is not None)
        assert cuts >= 1, f"{label} missed all polygons in bilateral 2.5D replay"


def test_iss102_rejects_vertex_connected_internal_deadend_creases() -> None:
    """PR #55 review fix: creases attached to a valid vertex that terminate inside the sheet must be rejected."""
    valid_4 = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="v"),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (0.5, 0.5)), fold_angle_deg=180.0, mountain=True, label="h_l"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=False, label="h_r"),
    ]
    diag_tr = FoldStep(step_index=3, crease_line=((0.5, 0.5), (0.7, 0.7)), fold_angle_deg=180.0, mountain=True, label="diag_tr")
    diag_bl = FoldStep(step_index=4, crease_line=((0.5, 0.5), (0.3, 0.3)), fold_angle_deg=180.0, mountain=False, label="diag_bl")
    res = validate_crease_pattern_physics(valid_4 + [diag_tr, diag_bl], paper_gsm=100.0, nose_fold_count=3, nose_length_ratio=0.4)
    assert res.flat_foldable_ok is False
    assert res.maekawa_violations >= 2
