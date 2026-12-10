"""Regression tests for origami/STL/Tier-0 fixes (T4, T5a, T5b)."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import (
    OrigamiAdapter,
    detect_strict_self_intersections,
    validate_tier0,
)
from milcy.origami.compiler import (
    gallivan_min_fold_length_m,
    paper_thickness_m,
    validate_crease_pattern_physics,
)
from milcy.origami.domain import FoldedFace
from milcy.origami.genome import FoldStep


# ---------------------------------------------------------------------------
# T4: kdr > 0.1433 false self-intersection, Tier-0 bounds, deduplication
# ---------------------------------------------------------------------------


def test_t4_kdr_015_no_false_self_intersection_and_tier0_valid() -> None:
    """kdr=0.15 (keel_beta=6.0 deg) must have 0 penetrations and pass Tier-0."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=0.15))
    cand = adapter.compile_candidate(cfg, candidate_id="t4-kdr015", include_macro=False)
    assert cand.geometry is not None
    assert cand.geometry.penetrations == 0
    assert cand.metadata["tier0_valid"] is True, cand.metadata["tier0_reasons"]


def test_t4_true_coplanar_cross_still_detected_with_separated_polygons() -> None:
    """True 3D coplanar '+' crossing must still be detected when polygons are passed."""
    f1 = FoldedFace(
        fid=1,
        poly3d=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.02), (0.0, 0.0, 0.02)),
        normal=(0.0, 1.0, 0.0),
        front=True,
        level=0,
        group="wing_l",
        role="wing",
        parent=None,
        centroid3d=(0.05, 0.0, 0.01),
        area_m2=0.002,
    )
    f2 = FoldedFace(
        fid=2,
        poly3d=((0.04, 0.0, -0.04), (0.06, 0.0, -0.04), (0.06, 0.0, 0.06), (0.04, 0.0, 0.06)),
        normal=(0.0, 1.0, 0.0),
        front=True,
        level=0,
        group="wing_r",
        role="wing",
        parent=None,
        centroid3d=(0.05, 0.0, 0.01),
        area_m2=0.002,
    )
    sep = {1: list(f1.poly3d), 2: list(f2.poly3d)}
    hits = detect_strict_self_intersections([f1, f2], adjacency=(), polygons=sep)
    assert len(hits) >= 1


def test_t4_validate_tier0_enforces_physical_bounds_without_raising() -> None:
    """Out-of-bounds physical parameters must return valid=False with reasons (no exception)."""
    adapter = OrigamiAdapter()
    bad_configs = [
        ("dihedral180", ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=180.0))),
        ("fc0", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=0))),
        ("ws_neg", ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=-0.5))),
        ("kl_neg", ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_layers=-5))),
    ]
    for cid, cfg in bad_configs:
        cand = adapter.compile_candidate(cfg, candidate_id=f"t4-{cid}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok is False, f"{cid} unexpectedly passed Tier-0"
        assert cand.metadata["tier0_valid"] is False
        assert len(reasons) >= 1

    # Valid boundary-adjacent configs must pass
    good_configs = [
        ("dih146", ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=14.6))),
        ("fc6", ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=6))),
        ("dih_m5", ParametricOrigamiConfig(wing=ParametricWingSpec(dihedral_deg=-5.0))),
    ]
    for cid, cfg in good_configs:
        cand = adapter.compile_candidate(cfg, candidate_id=f"t4-{cid}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert ok is True, f"{cid} failed Tier-0: {reasons}"


def test_t4_maekawa_violations_not_double_counted() -> None:
    """Duplicate _collect_vertex_clusters call must not double-count Maekawa violations."""
    steps = [
        FoldStep(step_index=0, crease_line=((0.5, 0.0), (0.5, 1.0)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=1, crease_line=((0.0, 0.5), (1.0, 0.5)), fold_angle_deg=180.0, mountain=True),
        FoldStep(step_index=2, crease_line=((0.25, 0.0), (0.25, 1.0)), fold_angle_deg=180.0, mountain=True),
    ]
    res = validate_crease_pattern_physics(steps, paper_gsm=80.0, nose_fold_count=3, nose_length_ratio=0.35)
    assert res.maekawa_violations >= 1
    maekawa_reasons = [r for r in res.reasons if "Maekawa" in r]
    assert len(maekawa_reasons) == len(set(maekawa_reasons)), f"Duplicate Maekawa reasons: {maekawa_reasons}"


def test_t4_paper_thickness_and_gallivan_reject_invalid_inputs() -> None:
    """paper_thickness_m and gallivan_min_fold_length_m must reject non-positive/NaN inputs."""
    for bad_gsm in (0.0, -80.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            paper_thickness_m(bad_gsm)

    for bad_t in (float("nan"), float("inf"), -1.0e-4):
        with pytest.raises(ValueError):
            gallivan_min_fold_length_m(bad_t, 4)

    assert paper_thickness_m(80.0) > 0.0
    assert math.isfinite(gallivan_min_fold_length_m(paper_thickness_m(80.0), 4))


def test_t4_check_uncut_continuity_called_once_per_compile() -> None:
    """compile_candidate must reuse cached check_uncut_continuity from extract_airframe_geometry."""
    import milcy.origami.adapter as adapter_mod

    orig_fn = adapter_mod.check_uncut_continuity
    with patch.object(adapter_mod, "check_uncut_continuity", wraps=orig_fn) as spy:
        adapter = OrigamiAdapter()
        cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="t4-cache", include_macro=False)
        assert cand.metadata["tier0_valid"] is True
        assert spy.call_count == 1


# ---------------------------------------------------------------------------
# T5a: Asymmetric keel A4 area preservation + STL keel-wing continuity
# ---------------------------------------------------------------------------


def test_t5a_asymmetric_keel_a4_area_preserved() -> None:
    """kou=0.48 with el=-8 deg must preserve full A4 area (rel error < 1e-4)."""
    from milcy.origami.domain import SHEET_LENGTH_M, SHEET_WIDTH_M

    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(crease_offset_u=0.48),
        wing=ParametricWingSpec(elevon_left_deg=-8.0, elevon_right_deg=-8.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="t5a-kou048-area", include_macro=False)
    assert cand.metadata["tier0_valid"] is True, cand.metadata["tier0_reasons"]
    _, folded = cand._folded_cache
    a4_area = SHEET_WIDTH_M * SHEET_LENGTH_M
    total_area = sum(f.area_m2 for f in folded.faces)
    rel_err = abs(total_area - a4_area) / a4_area
    assert rel_err < 1.0e-4, f"A4 area error too large: {rel_err:.6%}"


def test_t5a_asymmetric_keel_stl_no_keel_wing_gap(tmp_path) -> None:
    """kou=0.48 STL export must center the keel stack at actual keel z (gap < 0.5 mm)."""
    import numpy as np

    from milcy.cfd.stl_export import export_faces_to_stl

    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(
        keel=ParametricKeelSpec(crease_offset_u=0.48),
        wing=ParametricWingSpec(elevon_left_deg=-8.0, elevon_right_deg=-8.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="t5a-kou048-stl", include_macro=False)
    _, folded = cand._folded_cache
    stl_path = tmp_path / "kou048.stl"
    export_faces_to_stl(folded.faces, stl_path, thickness_m=0.0012, nose_thickness_m=0.0030)

    verts = [
        tuple(float(v) for v in line.split()[1:4])
        for line in stl_path.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("vertex ")
    ]
    arr = np.asarray(verts, dtype=float)
    keel_v = arr[arr[:, 1] < -0.005]
    wing_l_v = arr[(arr[:, 2] < -0.0045) & (np.abs(arr[:, 1]) < 0.003)]
    assert len(keel_v) > 0 and len(wing_l_v) > 0
    gap_mm = max(0.0, (float(keel_v[:, 2].min()) - float(wing_l_v[:, 2].max())) * 1000.0)
    assert gap_mm < 0.5, f"Keel-to-left-wing STL gap too large: {gap_mm:.3f} mm"


# ---------------------------------------------------------------------------
# T5b: Separate elevon_gusset crease styling & asymmetric gusset metadata
# ---------------------------------------------------------------------------


def test_t5b_asymmetric_elevon_gusset_metadata_and_crease_style() -> None:
    """el=+8, er=-8, wl=True must record asymmetric gusset L/R info and preserve independent badge & M/V polarity."""
    from milcy.origami.kernel_25d import compile_macro_origami
    from tools._crease_style import build_dynamic_badge_map, resolve_step_crease_style

    cfg = ParametricOrigamiConfig(
        wing=ParametricWingSpec(elevon_left_deg=8.0, elevon_right_deg=-8.0, has_winglet=True),
    )
    macros, steps = compile_macro_origami(cfg)

    gusset_macros = [m for m in macros if m.name == "elevon_gusset_fold"]
    assert len(gusset_macros) == 1
    gm = gusset_macros[0]
    assert gm.fold_type == "asymmetric"
    assert "左" in gm.desc and "右" in gm.desc
    assert "山" in gm.desc and "谷" in gm.desc

    bmap = build_dynamic_badge_map(steps)
    assert "elevon" in bmap and "elevon_gusset" in bmap
    assert bmap["elevon_gusset"] != bmap["elevon"]

    # elevon_gusset must NOT have its step_mountain overwritten by elevon_deg >= 0
    is_mtn_l, badge_l, _ = resolve_step_crease_style("elevon_gusset_l", False, cfg.wing, bmap)
    is_mtn_r, badge_r, _ = resolve_step_crease_style("elevon_gusset_r", True, cfg.wing, bmap)
    assert is_mtn_l is False
    assert is_mtn_r is True
    assert badge_l == bmap["elevon_gusset"]
    assert badge_r == bmap["elevon_gusset"]


def test_tier0_rejects_out_of_bounds_nose_taper_crease_winglet_keel() -> None:
    """Tier-0 must reject out-of-bounds nose_length_ratio, taper_ratio, crease_offset_u, winglet_angle_deg, keel_depth_ratio."""
    adapter = OrigamiAdapter()
    bad_configs = [
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_length_ratio=5.0)),
        ParametricOrigamiConfig(nose=ParametricNoseSpec(taper_ratio=-2.0)),
        ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=0.05)),
        ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=0.25)),
        ParametricOrigamiConfig(wing=ParametricWingSpec(winglet_angle_deg=180.0)),
    ]
    for i, cfg in enumerate(bad_configs):
        cand = adapter.compile_candidate(cfg, candidate_id=f"bad_t0_{i}", include_macro=False)
        ok, reasons = validate_tier0(cand)
        assert not ok, f"Expected bad_configs[{i}] to fail Tier-0"
        assert reasons


def test_clip_nose_crease_segment_does_not_extrapolate_internal_segment() -> None:
    """_clip_nose_crease_segment must clip without extrapolating short internal segments like nose_lock_l."""
    from tools.generate_printable_a4 import _clip_nose_crease_segment

    q0, q1 = _clip_nose_crease_segment((0.4352, 0.9200), (0.5000, 0.9200), is_left=True, nose_length_ratio=0.32)
    assert abs(q0[0] - 0.4352) < 1e-6 and abs(q1[0] - 0.5000) < 1e-6
    assert abs(q0[1] - 0.9200) < 1e-6 and abs(q1[1] - 0.9200) < 1e-6
