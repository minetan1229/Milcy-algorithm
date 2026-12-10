"""Regression tests for Cluster 02 (T-04, T-05, T-06): Origami feasibility & geometry guards."""

from __future__ import annotations

from dataclasses import replace
import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, extract_airframe_geometry, validate_tier0
from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M
from milcy.origami.genome import OrigamiGenome, fold_genome


# ---------------------------------------------------------------------------
# T-04: Asymmetric keel A4 area preservation, area conservation gate, bool keel_layers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("crease_offset_u", [0.48, 0.49, 0.50, 0.51, 0.52])
def test_t04_asymmetric_keel_preserves_a4_area_and_mass(crease_offset_u: float) -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=3),
        keel=ParametricKeelSpec(keel_depth_ratio=0.05, crease_offset_u=crease_offset_u),
        wing=ParametricWingSpec(elevon_left_deg=-15.0, elevon_right_deg=-15.0),
    )
    steps = adapter.compiler.compile_steps(cfg)
    fg = fold_genome(OrigamiGenome(steps=steps, key="t04", label="t04"))
    expected_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    total_area = sum(f.area_m2 for f in fg.faces)
    assert abs(total_area - expected_area) < 1.0e-6, (
        f"crease_offset_u={crease_offset_u}: area={total_area*1e6:.2f} mm2 vs A4={expected_area*1e6:.2f} mm2"
    )
    expected_mass = expected_area * 80.0e-3
    assert abs(fg.mass_kg - expected_mass) < 1.0e-6


def test_t04_extract_airframe_geometry_rejects_area_loss_but_keeps_synthetic_mass() -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig()
    steps = adapter.compiler.compile_steps(cfg)
    fg = fold_genome(OrigamiGenome(steps=steps, key="t04_gate", label="t04_gate"))

    # Truncate one face area by > 10 mm^2 to simulate area loss in 3D folded mesh
    bad_faces = list(fg.faces)
    bad_faces[0] = replace(bad_faces[0], area_m2=max(0.0, bad_faces[0].area_m2 - 2.0e-5))
    fg_bad = replace(fg, faces=bad_faces)
    geom_bad = extract_airframe_geometry(fg_bad, step_count=len(steps))
    assert geom_bad.fold_valid is False

    # Synthetic mass_kg=0.005 without altering faces must still pass validate_tier0
    cand = adapter.compile_candidate(cfg)
    cand_syn = replace(cand, geometry=replace(cand.geometry, mass_kg=0.005))
    ok, reasons = validate_tier0(cand_syn)
    assert ok is True, f"Synthetic mass_kg=0.005 should remain valid, got: {reasons}"


def test_t04_validate_tier0_rejects_bool_keel_layers() -> None:
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_layers=True))  # type: ignore[arg-type]
    cand = adapter.compile_candidate(cfg)
    ok, reasons = validate_tier0(cand)
    assert ok is False
    assert any("keel.keel_layers" in r for r in reasons), f"Missing keel.keel_layers reason: {reasons}"


# ---------------------------------------------------------------------------
# T-05: Crease audit deduplication, fail-closed replay, NaN thickness, NaN silhouette
# ---------------------------------------------------------------------------

def test_t05_crease_audit_does_not_triple_count_maekawa_violations() -> None:
    from milcy.origami.compiler import validate_crease_pattern_physics
    from milcy.origami.genome import FoldStep

    steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.2, 0.2), (0.8, 0.8)), fold_angle_deg=180.0, mountain=True),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=3)
    assert res.flat_foldable_ok is False
    dup_hits = [r for r in res.reasons if "Maekawa theorem violation at vertex (105.0mm, 148.5mm)" in r]
    assert len(dup_hits) <= 2, f"Expected deduplicated vertex violations (<=2), got {len(dup_hits)}: {res.reasons}"
    assert res.maekawa_violations < 5, f"Expected <5 (not triple-counted), got {res.maekawa_violations}"


def test_t05_crease_audit_fail_closed_on_replay_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    from milcy.origami import kernel_25d
    from milcy.origami.compiler import validate_crease_pattern_physics
    from milcy.origami.genome import FoldStep

    def _boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("simulated replay failure")

    monkeypatch.setattr(kernel_25d.Sequential2DOrigamiKernel, "clip_polygon", _boom)
    steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=3)
    assert res.flat_foldable_ok is False
    assert any("replay" in r.lower() for r in res.reasons), f"Expected replay failure reason, got: {res.reasons}"


def test_t05_folded_nose_thickness_propagates_nan() -> None:
    import math
    from milcy.origami.compiler import folded_nose_thickness_m

    val = folded_nose_thickness_m(float("nan"), 4)
    assert math.isnan(val), f"Expected NaN propagation, got {val!r}"


def test_t05_planform_area_silhouette_guards_non_finite_vertices() -> None:
    from types import SimpleNamespace
    from milcy.origami.geometry_utils import _planform_area_exact, planform_area_silhouette

    nan_face = SimpleNamespace(poly3d=[(float("nan"), 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.1)])
    inf_face = SimpleNamespace(poly3d=[(float("inf"), 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.0, 0.1)])
    assert planform_area_silhouette([nan_face]) == 0.0
    assert planform_area_silhouette([inf_face]) == 0.0
    assert _planform_area_exact([nan_face]) == 0.0
    assert _planform_area_exact([inf_face]) == 0.0


# ---------------------------------------------------------------------------
# T-06: 2.5D kernel asymmetric & negative elevon alignment with 3D mesh
# ---------------------------------------------------------------------------

def test_t06_asymmetric_opposite_elevon_emits_independent_steps_and_gussets() -> None:
    from milcy.origami.kernel_25d import compile_macro_origami

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=6.0, elevon_right_deg=-6.0, has_winglet=True),
    )
    macros, fold_steps = compile_macro_origami(cfg)
    by_name = {m.name: m for m in macros}
    step_by_label = {str(s.label): s for s in fold_steps}

    # Independent left/right elevon steps matching 3D crease lines and signs
    assert "elevon_reflex_trim_l" in by_name
    assert "elevon_reflex_trim_r" in by_name
    el_l = by_name["elevon_reflex_trim_l"]
    el_r = by_name["elevon_reflex_trim_r"]
    assert el_l.fold_type == "asymmetric" and el_r.fold_type == "asymmetric"
    assert el_l.angle_deg == pytest.approx(6.0) and el_l.mountain is True
    assert el_r.angle_deg == pytest.approx(6.0) and el_r.mountain is False
    assert (el_l.line_p0, el_l.line_p1) == step_by_label["elevon_l"].crease_line
    assert (el_r.line_p0, el_r.line_p1) == step_by_label["elevon_r"].crease_line

    # Independent left (winglet) and right (keel/body_r) gusset steps
    assert "elevon_gusset_fold_l" in by_name
    assert "elevon_gusset_fold_r" in by_name
    gl = by_name["elevon_gusset_fold_l"]
    gr = by_name["elevon_gusset_fold_r"]
    assert gl.fold_type == "asymmetric" and gr.fold_type == "asymmetric"
    assert "ウィングレット後端ガセット" in gl.desc
    assert "キール後端ガセット" in gr.desc
    assert gr.mountain is False and gr.angle_deg > 100.0


def test_t06_symmetric_negative_elevon_uses_keel_gusset_and_valley_desc() -> None:
    from milcy.origami.kernel_25d import compile_macro_origami

    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(elevon_left_deg=-5.0, elevon_right_deg=-5.0, has_winglet=True),
    )
    macros, _ = compile_macro_origami(cfg)
    by_name = {m.name: m for m in macros}
    el = by_name["elevon_reflex_trim"]
    assert el.fold_type == "bilateral_symmetric"
    assert el.angle_deg == pytest.approx(5.0)
    assert el.mountain is False
    assert "下向き" in el.desc or "谷折り" in el.desc

    g = by_name["elevon_gusset_fold"]
    assert g.fold_type == "bilateral_symmetric"
    assert "キール後端ガセット" in g.desc
    assert "ウィングレット後端ガセット" not in g.desc
