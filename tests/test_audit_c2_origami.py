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
