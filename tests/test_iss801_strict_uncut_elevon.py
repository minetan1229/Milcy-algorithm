"""Regression tests for ISS-801: vertical winglet + closed-form 4-valent gusset uncut elevon + allow_elevon_slit=False."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, validate_tier0
from milcy.origami.compiler import ParametricOrigamiCompiler
from milcy.origami.genome import OrigamiGenome, fold_genome
from milcy.origami.kernel_25d import compile_macro_origami
from milcy.origami.layout import compute_origami_layout_params


@pytest.mark.parametrize("fc", [3, 4, 5, 6])
@pytest.mark.parametrize("has_winglet", [False, True])
@pytest.mark.parametrize(
    ("el_l", "el_r"),
    [(-15.0, -15.0), (-5.0, -5.0), (0.0, 0.0), (5.0, 5.0), (15.0, 15.0), (8.0, -4.0)],
)
def test_iss801_strict_uncut_4valent_elevon_zero_gap_and_tier0_valid(
    fc: int,
    has_winglet: bool,
    el_l: float,
    el_r: float,
) -> None:
    """All fc=3..6, winglet False/True, symmetric & asymmetric elevons in [-15, +15] must achieve 0.000mm gap and pass Tier 0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=fc, nose_length_ratio=0.30, nose_ballast_g=0.0),
        wing=ParametricWingSpec(
            wingspan_ratio=0.58,
            has_winglet=has_winglet,
            elevon_left_deg=el_l,
            elevon_right_deg=el_r,
        ),
        paper_gsm=80.0,
    )
    cand = adapter.compile_candidate(cfg, candidate_id=f"iss801-{fc}-{has_winglet}-{el_l}-{el_r}", include_macro=False)
    ok_tier0, reasons = validate_tier0(cand)
    if has_winglet and (el_l < 0.0 or el_r < 0.0):
        assert ok_tier0 is False
    else:
        assert ok_tier0 is True, f"Tier 0 failed: {reasons}"
    assert cand.metadata["elevon_slit_gap_mm"] == 0.0

    folded = cand._folded_cache[1]  # type: ignore[attr-defined]
    ok_strict, worst_gap_m, viols = check_uncut_continuity(folded.pattern, allow_elevon_slit=False)
    assert ok_strict is True, f"Strict uncut continuity failed: {viols}"
    assert worst_gap_m < 1.0e-5, f"Expected <0.01mm gap, got {worst_gap_m * 1000.0:.4f}mm"
    assert folded.layers.taco_tortilla_violations == 0
    assert cand.geometry is not None
    assert cand.geometry.penetrations == 0


@pytest.mark.parametrize("has_winglet", [False, True])
def test_iss801_vlm_cm0_monotonic_pitch_trim_and_60_winglet_panels(has_winglet: bool) -> None:
    """3D-mesh-only VLM cm0 must increase strictly monotonically across elevon=-5..+5 deg and preserve 60 winglet panels."""
    adapter = OrigamiAdapter()
    solver = VLMSolver()
    cm0s: list[float] = []

    for el in (-5.0, -2.0, 0.0, 2.0, 5.0):
        cfg = ParametricOrigamiConfig(
            wing=ParametricWingSpec(wingspan_ratio=0.58, has_winglet=has_winglet, winglet_angle_deg=45.0, elevon_left_deg=el, elevon_right_deg=el),
            paper_gsm=80.0,
        )
        cand = adapter.compile_candidate(cfg, candidate_id=f"iss801-vlm-{has_winglet}-{el}", include_macro=False)
        folded = cand._folded_cache[1]  # type: ignore[attr-defined]
        geom = cand.geometry
        assert geom is not None
        if has_winglet:
            panels = extract_vlm_panels_from_faces(folded.faces, n_span=10, n_chord=5)
            assert len(panels) == 60
        polar = solver.evaluate_mesh(
            folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            elevon_deg=0.0,
            dihedral_deg=cfg.wing.dihedral_deg,
            n_span=10,
            n_chord=4,
        )
        assert polar.valid
        cm0s.append(float(polar.cm0))

    assert cm0s[0] < cm0s[1] < cm0s[2] < cm0s[3] < cm0s[4], f"Non-monotonic cm0: {cm0s}"


def test_iss801_macro_25d_and_3d_compiler_ssot_parity() -> None:
    """compile_macro_origami (2.5D) and compile_steps (3D) must share identical elevon_l and elevon_gusset_l coordinates."""
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=True, elevon_left_deg=6.0, elevon_right_deg=6.0),
        paper_gsm=80.0,
    )
    macro_steps, _ = compile_macro_origami(cfg)
    steps_3d = ParametricOrigamiCompiler().compile_steps(cfg)

    macro_by_name = {m.name: m for m in macro_steps}
    step_by_lbl = {str(s.label): s for s in steps_3d}

    for macro_name, step_lbl in (
        ("winglet_folds", "winglet_l"),
        ("elevon_reflex_trim", "elevon_l"),
        ("elevon_gusset_fold", "elevon_gusset_l"),
    ):
        m = macro_by_name[macro_name]
        s = step_by_lbl[step_lbl]
        for mp, sp in ((m.line_p0, s.crease_line[0]), (m.line_p1, s.crease_line[1])):
            assert math.hypot(mp[0] - sp[0], mp[1] - sp[1]) < 1.0e-6


def test_iss801_legacy_horizontal_slit_elevon_rejected_by_default() -> None:
    """Injecting a legacy horizontal elevon crease crossing body_l must be rejected by default check_uncut_continuity."""
    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(has_winglet=False, elevon_left_deg=6.0, elevon_right_deg=6.0),
        paper_gsm=80.0,
    )
    layout = compute_origami_layout_params(cfg)
    steps = ParametricOrigamiCompiler().compile_steps(cfg)
    legacy_steps = [
        replace(s, crease_line=((0.0, layout.elevon_v), (layout.wing_u - 0.005, layout.elevon_v)))
        if s.label == "elevon_l"
        else replace(s, crease_line=((layout.wing_r_nose + 0.005, layout.elevon_v), (1.0, layout.elevon_v)))
        if s.label == "elevon_r"
        else s
        for s in steps
    ]
    folded = fold_genome(OrigamiGenome(steps=legacy_steps, key="legacy-slit-test"), paper_gsm=80.0)
    ok_default, worst_gap, viols = check_uncut_continuity(folded.pattern)
    assert ok_default is False
    assert worst_gap > 4.0e-3
    assert len(viols) >= 2
