"""Regression tests for T-01 (PRA-01): negative elevon must not invert winglet normals or collapse winglet VLM area."""

from __future__ import annotations

import math

import pytest

from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, check_uncut_continuity, validate_tier0
from milcy.origami.compiler import ParametricOrigamiCompiler
from milcy.origami.kernel_25d import compile_macro_origami


def _make_cfg(el_l: float, el_r: float) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=4,
            taper_ratio=0.65,
            nose_length_ratio=0.28,
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(keel_depth_ratio=0.08),
        wing=ParametricWingSpec(
            wingspan_ratio=0.75,
            dihedral_deg=3.5,
            elevon_left_deg=el_l,
            elevon_right_deg=el_r,
        ),
    )


@pytest.mark.parametrize("el", [-15.0, -10.0, -2.0])
def test_t01_negative_elevon_preserves_winglet_normals_area_and_vlm_stability(el: float) -> None:
    """Negative elevons must keep both winglets upright (no Z-normal inversion, area collapse, or CLa/SM drop)."""
    adapter = OrigamiAdapter()
    vlm = VLMSolver(device="cpu")

    cand0 = adapter.compile_candidate(_make_cfg(0.0, 0.0), candidate_id="t01-base", include_macro=False)
    f0 = cand0._folded_cache[1]  # type: ignore[attr-defined]
    g0 = cand0.geometry
    assert g0 is not None
    panels0 = extract_vlm_panels_from_faces(f0.faces)
    wl_area0 = sum(pn.area for pn in panels0[32:])
    p0 = vlm.evaluate_mesh(
        f0.faces,
        g0.cg_m,
        float(g0.planform_area_m2),
        g0.chord_m,
        g0.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=3.5,
    )
    sm0 = -p0.cm_alpha / p0.cl_alpha

    cand = adapter.compile_candidate(_make_cfg(el, el), candidate_id=f"t01-neg-{el}", include_macro=False)
    ok_tier0, reasons = validate_tier0(cand)
    assert ok_tier0 is True, f"Tier 0 failed at el={el}: {reasons}"
    f = cand._folded_cache[1]  # type: ignore[attr-defined]
    g = cand.geometry
    assert g is not None
    ok_strict, worst_gap_m, viols = check_uncut_continuity(f.pattern, allow_elevon_slit=False)
    assert ok_strict is True and worst_gap_m < 1.0e-5, f"Uncut continuity failed: {worst_gap_m}, {viols}"
    assert f.layers.taco_tortilla_violations == 0
    assert g.penetrations == 0

    panels = extract_vlm_panels_from_faces(f.faces)
    assert len(panels) == len(panels0)
    wl_area = sum(pn.area for pn in panels[32:])
    wl_left_n = panels[32].normal
    wl_right_n = panels[36].normal

    assert wl_left_n[2] > 0.5, f"Left winglet normal Z inverted at el={el}: {wl_left_n}"
    assert wl_right_n[2] < -0.5, f"Right winglet normal Z inverted at el={el}: {wl_right_n}"
    assert wl_area >= 0.99 * wl_area0, f"Winglet area collapsed at el={el}: {wl_area*1e4:.2f} vs {wl_area0*1e4:.2f} cm2"

    p = vlm.evaluate_mesh(
        f.faces,
        g.cg_m,
        float(g.planform_area_m2),
        g.chord_m,
        g.wingspan_m,
        speed_mps=8.0,
        dihedral_deg=3.5,
    )
    sm = -p.cm_alpha / p.cl_alpha
    # Dimensional lift slope CLa * S is invariant to ref-area convention; SM is dimensionless.
    cla_s0 = p0.cl_alpha * float(g0.planform_area_m2)
    cla_s = p.cl_alpha * float(g.planform_area_m2)
    assert abs(cla_s - cla_s0) / cla_s0 < 0.03, f"CLa*S distorted: {cla_s:.5f} vs {cla_s0:.5f}"
    assert abs(sm - sm0) / max(abs(sm0), 0.05) < 0.05, f"SM distorted: {sm:.4f} vs {sm0:.4f}"


def test_t01_asymmetric_elevon_preserves_opposite_winglet_normal_z_signs() -> None:
    """Asymmetric elevon (-3, +3) must keep left winglet +Z and right winglet -Z."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(_make_cfg(-3.0, 3.0), candidate_id="t01-asym", include_macro=False)
    ok_tier0, reasons = validate_tier0(cand)
    assert ok_tier0 is True, f"Tier 0 failed: {reasons}"
    f = cand._folded_cache[1]  # type: ignore[attr-defined]
    panels = extract_vlm_panels_from_faces(f.faces)
    assert panels[32].normal[2] > 0.5, f"Left winglet Z inverted: {panels[32].normal}"
    assert panels[36].normal[2] < -0.5, f"Right winglet Z inverted: {panels[36].normal}"


def test_t01_negative_elevon_macro_25d_and_3d_ssot_parity() -> None:
    """2.5D macro instructions and 3D compiler must agree on negative elevon and keel gusset creases."""
    cfg = _make_cfg(-6.0, -6.0)
    macro_steps, _ = compile_macro_origami(cfg)
    steps_3d = ParametricOrigamiCompiler().compile_steps(cfg)
    macro_by_name = {m.name: m for m in macro_steps}
    step_by_lbl = {str(s.label): s for s in steps_3d}

    for macro_name, step_lbl in (
        ("elevon_reflex_trim", "elevon_l"),
        ("elevon_gusset_fold", "elevon_gusset_l"),
    ):
        m = macro_by_name[macro_name]
        s = step_by_lbl[step_lbl]
        for mp, sp in ((m.line_p0, s.crease_line[0]), (m.line_p1, s.crease_line[1])):
            assert math.hypot(mp[0] - sp[0], mp[1] - sp[1]) < 1.0e-6
