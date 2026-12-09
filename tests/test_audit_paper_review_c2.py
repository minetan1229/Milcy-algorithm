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
