"""Tests for physical hand-foldability constraints under strict_v2=True (Issue #145)."""

from __future__ import annotations

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    MIN_HAND_FOLD_CREASE_LENGTH_MM,
    MIN_HAND_FOLD_FACE_WIDTH_MM,
    MIN_HOLDABLE_ELEVON_DEG,
    OrigamiAdapter,
    validate_tier0,
)
from tools.run_paper_benchmarks import reference_hand_designs


def test_strict_v2_rejects_submillimeter_4valent_gusset_and_tiny_elevon() -> None:
    """Simultaneous winglet + tiny elevon creates a ~0.63 mm 4-valent gusset and unholdable 1 deg trim."""
    cfg_unfoldable = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.09),
        wing=ParametricWingSpec(
            wingspan_ratio=0.55,
            dihedral_deg=4.0,
            elevon_left_deg=1.0,
            elevon_right_deg=1.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter_v1 = OrigamiAdapter(strict_v2=False)
    cand_v1 = adapter_v1.compile_candidate(cfg_unfoldable, candidate_id="legacy-gusset-v1")
    ok_v1, _ = validate_tier0(cand_v1, strict_v2=False)
    assert ok_v1 is True

    ok_v2, reasons_v2 = validate_tier0(cand_v1, strict_v2=True)
    assert ok_v2 is False
    assert any("paper springback floor" in r for r in reasons_v2)
    assert any("minimum panel/gusset width" in r for r in reasons_v2)


def test_strict_v2_rejects_tiny_multilayer_nose_crease() -> None:
    """fold_count=5 produces a ~5.6 mm oblique nose crease below the 7.0 mm hand-fold floor."""
    cfg_fc5 = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.58,
            dihedral_deg=3.5,
            elevon_left_deg=0.0,
            elevon_right_deg=0.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter = OrigamiAdapter(strict_v2=True)
    cand = adapter.compile_candidate(cfg_fc5, candidate_id="fc5-tiny-nose")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert ok_v2 is False
    assert any(f"< min {MIN_HAND_FOLD_CREASE_LENGTH_MM:.1f} mm" in r for r in reasons_v2)


def test_strict_v2_rejects_narrow_gusset_even_with_holdable_elevon() -> None:
    """Winglet + 5 deg elevon still produces a ~2.42 mm gusset (< 3.0 mm floor) and is rejected under strict_v2."""
    cfg_narrow = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.30, nose_ballast_g=0.0),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.60,
            dihedral_deg=3.5,
            elevon_left_deg=5.0,
            elevon_right_deg=5.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
        paper_gsm=80.0,
    )
    adapter = OrigamiAdapter(strict_v2=True)
    cand = adapter.compile_candidate(cfg_narrow, candidate_id="narrow-gusset-5deg")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    assert ok_v2 is False
    assert any(f"< min {MIN_HAND_FOLD_FACE_WIDTH_MM:.1f} mm" in r for r in reasons_v2)


def test_reference_hand_designs_all_pass_strict_v2_hand_foldability() -> None:
    """All canonical reference_hand_designs must pass strict_v2 physical hand-foldability."""
    assert MIN_HAND_FOLD_CREASE_LENGTH_MM == 7.0
    assert MIN_HAND_FOLD_FACE_WIDTH_MM == 3.0
    assert MIN_HOLDABLE_ELEVON_DEG == 2.0

    adapter = OrigamiAdapter(strict_v2=True)
    refs = reference_hand_designs()
    assert len(refs) == 3
    for name, cfg in refs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
        assert ok_v2 is True, f"{name} failed strict_v2 hand-foldability: {reasons_v2}"
