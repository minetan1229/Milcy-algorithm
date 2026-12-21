"""Regression tests for ISS-102: 2.5D replay left-half miss, slit/dead-end detection, and Z-layer convention."""

from __future__ import annotations

import pytest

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


@pytest.mark.benchmark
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


def test_iss101_quarter_fold_passes_maekawa_and_kawasaki() -> None:
    """Sequential orthogonal quarter-fold (2x 180 deg folds) must satisfy Kawasaki/Maekawa without false positives."""
    for m1 in (True, False):
        for m2 in (True, False):
            s1 = FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=m1, label="c1")
            s2 = FoldStep(step_index=2, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=m2, label="c2")
            res = validate_crease_pattern_physics([s1, s2], paper_gsm=80.0, nose_fold_count=2, nose_length_ratio=0.5)
            assert res.flat_foldable_ok is True, f"m1={m1}, m2={m2} failed: {res.reasons}"
            assert res.kawasaki_max_error_deg == 0.0
            assert res.maekawa_violations == 0
            assert res.reasons == ()


def test_iss101_true_maekawa_violations_rejected_without_double_count() -> None:
    """True Maekawa violations (4M/0V and 2M/2V at an interior 4-ray vertex) must be rejected with mv == 1."""
    rays_4m = [
        FoldStep(step_index=0, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r0"),
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="r90"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r180"),
        FoldStep(step_index=3, crease_line=((0.5, 0.5), (0.5, 0.0)), fold_angle_deg=180.0, mountain=True, label="r270"),
    ]
    res_4m = validate_crease_pattern_physics(rays_4m, paper_gsm=80.0, nose_fold_count=2, nose_length_ratio=0.5)
    assert res_4m.flat_foldable_ok is False
    assert res_4m.maekawa_violations == 1
    assert any("Maekawa theorem violation" in r for r in res_4m.reasons)

    rays_2m2v = [
        FoldStep(step_index=0, crease_line=((0.5, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r0"),
        FoldStep(step_index=1, crease_line=((0.5, 0.5), (0.5, 1.0)), fold_angle_deg=180.0, mountain=False, label="r90"),
        FoldStep(step_index=2, crease_line=((0.5, 0.5), (0.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="r180"),
        FoldStep(step_index=3, crease_line=((0.5, 0.5), (0.5, 0.0)), fold_angle_deg=180.0, mountain=False, label="r270"),
    ]
    res_2m2v = validate_crease_pattern_physics(rays_2m2v, paper_gsm=80.0, nose_fold_count=2, nose_length_ratio=0.5)
    assert res_2m2v.flat_foldable_ok is False
    assert res_2m2v.maekawa_violations == 1
    assert any("Maekawa theorem violation" in r for r in res_2m2v.reasons)


def test_iss102_asymmetric_keel_long_nose_reaches_top_edge_without_tear_or_fold_violation() -> None:
    """ISS-102: asymmetric keel (u_c in [0.48, 0.52]) + long nose must hit v=1.0 with zero tear & valid Kawasaki/Maekawa."""
    from milcy.interfaces import ParametricKeelSpec
    from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity
    from milcy.origami.genome import adjacent_panel_pairs
    from milcy.origami.layout import compute_origami_layout_params

    adapter = OrigamiAdapter()
    for ku in (0.48, 0.49, 0.50, 0.51, 0.52):
        for fc in (3, 4, 5, 6):
            cfg = ParametricOrigamiConfig(
                keel=ParametricKeelSpec(crease_offset_u=ku),
                nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.55, taper_ratio=0.85),
            )
            lay = compute_origami_layout_params(cfg)
            assert max(lay.crease_l[0][1], lay.crease_l[1][1]) >= 0.9999
            assert max(lay.crease_r[0][1], lay.crease_r[1][1]) >= 0.9999
            if ku == 0.50:
                assert abs(lay.eff_nose_v - 0.658) < 1.0e-12

            cand = adapter.compile_candidate(cfg, candidate_id=f"asym-{ku:.2f}-fc{fc}")
            assert cand.metadata["tier0_valid"] is True, f"ku={ku}, fc={fc}: {cand.metadata.get('tier0_reasons')}"
            folded = getattr(cand, "_folded_cache")[1]
            ok_s, gap_s, viols_s = check_uncut_continuity(
                folded.pattern, adjacency=adjacent_panel_pairs(folded.pattern), allow_elevon_slit=True
            )
            assert ok_s is True and gap_s < 1.0e-5 and not viols_s
            assert cand.raw_genome is not None
            audit = validate_crease_pattern_physics(
                cand.raw_genome.steps, paper_gsm=cfg.paper_gsm, nose_fold_count=fc, nose_length_ratio=0.55
            )
            assert audit.flat_foldable_ok is True and audit.maekawa_violations == 0
