"""Regression & TO-DOMINANT speedup tests for Cluster 02 (T-04, T-05, T-06, T-07)."""

from __future__ import annotations

from milcy.origami.compiler import validate_crease_pattern_physics
from milcy.origami.genome import FoldStep


def test_t04_validate_crease_pattern_physics_no_duplicate_vertex_counts() -> None:
    """T-04: Interior vertices must be counted once (no 2x/3x inflation from duplicate clustering)."""
    steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True, label="f1"),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True, label="f2"),
        FoldStep(step_index=2, crease_line=((0.0, 0.25), (1.0, 0.25)), fold_angle_deg=180.0, mountain=True, label="f3"),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=3)
    assert not res.flat_foldable_ok
    assert res.maekawa_violations == 2
    assert len(res.reasons) == 2


def test_t05_compile_macro_origami_asymmetric_elevons_and_gussets() -> None:
    """T-05: Opposite-sign / asymmetric elevons must emit separate left/right macros with true angles & gussets."""
    from milcy.interfaces import (
        ParametricKeelSpec,
        ParametricNoseSpec,
        ParametricOrigamiConfig,
        ParametricWingSpec,
    )
    from milcy.origami.kernel_25d import compile_macro_origami

    cfg_asym = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75, dihedral_deg=3.5, elevon_left_deg=6.0, elevon_right_deg=-6.0, has_winglet=True
        ),
    )
    macros, fsteps = compile_macro_origami(cfg_asym)
    by_name = {m.name: m for m in macros}
    assert "elevon_reflex_trim_l" in by_name and "elevon_reflex_trim_r" in by_name
    assert by_name["elevon_reflex_trim_l"].fold_type == "asymmetric"
    assert by_name["elevon_reflex_trim_r"].fold_type == "asymmetric"
    assert abs(by_name["elevon_reflex_trim_l"].angle_deg - 6.0) < 1e-6
    assert abs(by_name["elevon_reflex_trim_r"].angle_deg - 6.0) < 1e-6
    assert by_name["elevon_reflex_trim_l"].mountain is True
    assert by_name["elevon_reflex_trim_r"].mountain is False

    assert "elevon_gusset_fold_l" in by_name and "elevon_gusset_fold_r" in by_name
    step_by_lbl = {str(s.label): s for s in fsteps}
    assert abs(by_name["elevon_gusset_fold_l"].angle_deg - abs(step_by_lbl["elevon_gusset_l"].fold_angle_deg)) < 1e-6
    assert abs(by_name["elevon_gusset_fold_r"].angle_deg - abs(step_by_lbl["elevon_gusset_r"].fold_angle_deg)) < 1e-6

    # Symmetric case must still emit single bilateral_symmetric elevon_reflex_trim & elevon_gusset_fold
    cfg_sym = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
    )
    sym_macros, _ = compile_macro_origami(cfg_sym)
    sym_names = {m.name: m for m in sym_macros}
    assert "elevon_reflex_trim" in sym_names and sym_names["elevon_reflex_trim"].fold_type == "bilateral_symmetric"
    assert "elevon_gusset_fold" in sym_names and sym_names["elevon_gusset_fold"].fold_type == "bilateral_symmetric"


def test_t06_detect_strict_self_intersections_and_uncut_cache(monkeypatch) -> None:
    """T-06: Unit-normal normalization, zero-normal safe skip, tilted plane guard, and uncut continuity cache."""
    import milcy.origami.adapter as adapter_mod
    from milcy.interfaces import ParametricKeelSpec, ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.genome import FoldedFace

    def _face(fid: int, pts, normal):
        return FoldedFace(fid=fid, poly3d=pts, normal=normal, front=True, level=0, group="wing", role="wing", parent=None, centroid3d=pts[0], area_m2=1e-4)

    # Coplanar '+' crossing on tilted plane x+y+z=0 with non-unit normal (2, 2, 2)
    f_a = _face(0, [(-0.02, 0.01, 0.01), (0.02, -0.01, -0.01), (0.01, -0.02, 0.01), (-0.01, 0.02, -0.01)], (2.0, 2.0, 2.0))
    f_b = _face(1, [(-0.01, -0.01, 0.02), (0.01, 0.01, -0.02), (0.02, -0.01, -0.01), (-0.02, 0.01, 0.01)], (3.0, 3.0, 3.0))
    # Parallel non-coplanar shift by 1e-3 along (1,1,1)/sqrt(3)
    d = 1.0e-3 / (3.0 ** 0.5)
    f_b_sep = _face(2, [(x + d, y + d, z + d) for x, y, z in f_b.poly3d], (3.0, 3.0, 3.0))
    # Zero-normal degenerate face must be skipped without error
    f_zero = _face(3, [(0.0, 0.0, 0.0), (0.01, 0.0, 0.0), (0.0, 0.01, 0.0)], (0.0, 0.0, 0.0))

    assert len(adapter_mod.detect_strict_self_intersections([f_a, f_b])) == 1
    assert len(adapter_mod.detect_strict_self_intersections([f_a, f_b_sep])) == 0
    assert len(adapter_mod.detect_strict_self_intersections([f_a, f_zero])) == 0

    # Verify check_uncut_continuity is called only once per compile_candidate via _cached_uncut_strict
    calls = {"n": 0}
    orig_check = adapter_mod.check_uncut_continuity

    def _counted(*args, **kwargs):
        calls["n"] += 1
        return orig_check(*args, **kwargs)

    monkeypatch.setattr(adapter_mod, "check_uncut_continuity", _counted)
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
    )
    cand = adapter_mod.OrigamiAdapter().compile_candidate(cfg, include_macro=False)
    assert calls["n"] == 1
    assert hasattr(cand._folded_cache[1], "_cached_uncut_strict")


def test_t07_clip_segment_to_poly_edges_3d_parity_and_degenerate_guard() -> None:
    """T-07: Exact 3D edge clipping parity and 1e-6 degenerate-edge zero-division guard."""
    from milcy.origami.domain import _clip_segment_to_poly_edges_3d

    # Collinear overlap on tilted 3D edge
    poly = [(0.0, 0.0, 0.0), (0.04, 0.03, 0.0), (0.04, 0.03, 0.02), (0.0, 0.0, 0.02)]
    res = _clip_segment_to_poly_edges_3d((-0.04, -0.03, 0.0), (0.02, 0.015, 0.0), poly)
    assert res is not None
    assert max(abs(a - b) for a, b in zip(res[0], (0.0, 0.0, 0.0))) < 1.0e-12
    assert max(abs(a - b) for a, b in zip(res[1], (0.02, 0.015, 0.0))) < 1.0e-12

    # Parallel offset > 1e-4 must return None
    assert _clip_segment_to_poly_edges_3d((0.0, 0.0, 2.0e-4), (0.04, 0.03, 2.0e-4), poly) is None

    # Degenerate edge (<= 1e-6) must be safely skipped without ZeroDivisionError
    deg_poly = [(0.0, 0.0, 0.0), (1.0e-6, 0.0, 0.0), (0.0, 0.0, 0.0)]
    assert _clip_segment_to_poly_edges_3d((-0.01, 0.0, 0.0), (0.01, 0.0, 0.0), deg_poly) is None

    # Just above 1e-6 threshold must clip cleanly
    tiny_poly = [(0.0, 0.0, 0.0), (2.0e-6, 0.0, 0.0), (2.0e-6, 0.01, 0.0)]
    res_tiny = _clip_segment_to_poly_edges_3d((-0.01, 0.0, 0.0), (0.01, 0.0, 0.0), tiny_poly)
    assert res_tiny is not None
    assert abs((res_tiny[1][0] - res_tiny[0][0]) - 2.0e-6) < 1.0e-12

    # Degenerate query segment (<= 1e-6) returns None
    assert _clip_segment_to_poly_edges_3d((0.0, 0.0, 0.0), (5.0e-7, 0.0, 0.0), poly) is None
