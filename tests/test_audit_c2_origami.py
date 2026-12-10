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
