"""Regression tests for topology, computational geometry, and origami geometry audit (P1-1..P1-5, P2-1..P2-4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from milcy.cfd.stl_export import export_faces_to_stl
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.compiler import ParametricOrigamiCompiler, check_vertex_kawasaki_maekawa
from milcy.origami.domain import (
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    apply_aeroelastic,
    build_mesh,
)
from milcy.origami.geometry_utils import validate_flat_foldable_vertex
from milcy.origami.kernel_25d import clip_uv_segment, make_reflection_matrix, matvec3
from milcy.origami.layout import compute_origami_layout_params


def test_p1_1_stl_coplanar_axis_aligned_clustering(tmp_path: Path) -> None:
    """Overlapping coplanar faces on axis-aligned planes (e.g. y=0) must be separated into distinct STL slabs."""

    class _Face:
        def __init__(self, poly3d, group: str = "wing_l") -> None:
            self.poly3d = poly3d
            self.group = group

    f1 = _Face([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.0, 0.1), (0.0, 0.0, 0.1)])
    f2 = _Face([(0.02, 0.0, 0.02), (0.08, 0.0, 0.02), (0.08, 0.0, 0.08), (0.02, 0.0, 0.08)])
    stl_path = tmp_path / "coplanar.stl"
    export_faces_to_stl([f1, f2], stl_path, thickness_m=0.001)
    ys = {
        round(float(ln.strip().split()[2]), 7)
        for ln in stl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip().startswith("vertex ")
    }
    assert len(ys) == 4, f"Coincident STL slabs detected: unique y levels = {sorted(ys)}"


def test_p1_2_keel_depth_bifurcation_no_layer_inversion() -> None:
    """Keel depth ratios > 0.143 (keel_beta > 5.73 deg) must not invert left/right keel stacks or self-penetrate."""
    adapter = OrigamiAdapter()
    for kd in (0.14, 0.145, 0.15):
        cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(keel_depth_ratio=kd))
        cand = adapter.compile_candidate(cfg, candidate_id=f"repro_kd_{kd:.3f}")
        assert cand.geometry is not None
        assert cand.geometry.penetrations == 0, f"kd={kd} had {cand.geometry.penetrations} penetrations"
        assert cand.metadata["tier0_valid"] is True, f"kd={kd} rejected: {cand.metadata['tier0_reasons']}"


def test_p1_3_liang_barsky_uv_clip_preserves_crease_direction() -> None:
    """Clipping reflected 6th-fold UV segment to [0,1]^2 must preserve exact crease direction."""
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=6, nose_length_ratio=0.22, taper_ratio=0.40)
    )
    p = compute_origami_layout_params(cfg)
    m_crn = make_reflection_matrix(
        p.crease_l[0],
        (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
        SHEET_WIDTH_M,
        SHEET_LENGTH_M,
    )
    raw0 = matvec3(m_crn, (p.keel_offset_u - 0.04, p.tip_v3, 1.0))[:2]
    raw1 = matvec3(m_crn, (p.keel_offset_u - 0.01, p.tip_v3, 1.0))[:2]
    c0, c1 = clip_uv_segment(raw0, raw1)
    v_raw = np.array([(raw1[0] - raw0[0]) * SHEET_WIDTH_M, (raw1[1] - raw0[1]) * SHEET_LENGTH_M])
    v_clip = np.array([(c1[0] - c0[0]) * SHEET_WIDTH_M, (c1[1] - c0[1]) * SHEET_LENGTH_M])
    cos_a = float(np.dot(v_raw, v_clip) / (np.linalg.norm(v_raw) * np.linalg.norm(v_clip)))
    ang_err_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    assert ang_err_deg < 1.0e-6, f"Crease direction warped by {ang_err_deg:.4f} deg"

    # Also verify compiled nose_tuck_l step preserves exact direction
    steps = ParametricOrigamiCompiler().compile_steps(cfg)
    tuck_l = next(s for s in steps if s.label == "nose_tuck_l")
    s0, s1 = tuck_l.crease_line
    v_step = np.array([(s1[0] - s0[0]) * SHEET_WIDTH_M, (s1[1] - s0[1]) * SHEET_LENGTH_M])
    cos_s = float(np.dot(v_raw, v_step) / (np.linalg.norm(v_raw) * np.linalg.norm(v_step)))
    assert math.degrees(math.acos(max(-1.0, min(1.0, cos_s)))) < 1.0e-6


def test_p1_4_big_little_big_and_zero_assignment_rejected() -> None:
    """Single-vertex flat-foldability must reject Big-Little-Big self-intersections and unassigned (0) creases."""
    # Invalid: strict local minimum sector 30 deg bounded by two Mountain creases (+1, +1)
    k_ok, m_ok, _ = check_vertex_kawasaki_maekawa([30.0, 100.0, 150.0, 80.0], [1, 1, 1, -1])
    g_ok, g_errs = validate_flat_foldable_vertex(
        [math.radians(a) for a in (30.0, 100.0, 150.0, 80.0)], [1, 1, 1, -1]
    )
    assert not (k_ok and m_ok), "compiler accepted Big-Little-Big invalid vertex"
    assert not g_ok and any("Big-Little-Big" in e for e in g_errs)

    # Valid: same angles with opposite signs around minimum sector 30 deg (+1, -1)
    k_ok2, m_ok2, _ = check_vertex_kawasaki_maekawa([30.0, 100.0, 150.0, 80.0], [1, -1, 1, 1])
    g_ok2, _ = validate_flat_foldable_vertex(
        [math.radians(a) for a in (30.0, 100.0, 150.0, 80.0)], [1, -1, 1, 1]
    )
    assert k_ok2 and m_ok2 and g_ok2

    # Invalid: unassigned crease (0) must never be coerced to Valley (-1)
    _, m0_ok, _ = check_vertex_kawasaki_maekawa([90.0, 90.0, 90.0, 90.0], [1, 1, 1, 0])
    g0_ok, _ = validate_flat_foldable_vertex([math.pi * 0.5] * 4, [1, 1, 1, 0])
    assert not m0_ok and not g0_ok


def test_p1_5_crease_offset_u_asymmetry_remains_flat_foldable() -> None:
    """Off-center crease_offset_u in [0.48, 0.52] must keep nose creases meeting on u=keel_offset_u."""
    adapter = OrigamiAdapter()
    for ko in (0.48, 0.50, 0.52):
        cfg = ParametricOrigamiConfig(keel=ParametricKeelSpec(crease_offset_u=ko))
        cand = adapter.compile_candidate(cfg, candidate_id=f"repro_ko_{ko:.2f}")
        assert cand.geometry is not None
        assert cand.geometry.flat_foldable_ok is True, f"ko={ko}: {cand.metadata['foldability_reasons']}"
        assert cand.geometry.penetrations == 0, f"ko={ko}: penetrations={cand.geometry.penetrations}"
        assert cand.metadata["tier0_valid"] is True, f"ko={ko}: {cand.metadata['tier0_reasons']}"


def test_p2_1_no_dangling_crease_links_in_compiled_pattern() -> None:
    """Compiled CreasePattern faces must contain zero dangling CreaseLink neighbour_fid references."""
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(ParametricOrigamiConfig(), candidate_id="links_check")
    folded = cand._folded_cache[1]
    valid_fids = {f.fid for f in folded.pattern.faces}
    dangling = [
        (f.fid, lk.neighbour_fid)
        for f in folded.pattern.faces
        for lk in f.links
        if lk.neighbour_fid not in valid_fids
    ]
    assert not dangling, f"Found {len(dangling)} dangling CreaseLinks"


def test_p2_2_consistent_penetration_alpha_between_extract_and_tier0() -> None:
    """extract_airframe_geometry and validate_tier0 must agree on penetration counts."""
    adapter = OrigamiAdapter()
    cfg = ParametricOrigamiConfig(wing=ParametricWingSpec(wingspan_ratio=0.9, winglet_angle_deg=10.0))
    cand = adapter.compile_candidate(cfg, candidate_id="alpha_sync")
    assert cand.geometry is not None
    has_pen_reason = any("self-penetration" in r.lower() or "self-intersection" in r.lower() for r in cand.metadata["tier0_reasons"])
    assert (cand.geometry.penetrations > 0) == has_pen_reason


def test_p2_3_apply_aeroelastic_preserves_sheet_thickness_under_twist() -> None:
    """Twisting a double-sided OrigamiMesh must displace top and bottom skins coherently without thickness inflation."""
    mesh0 = build_mesh("classic_dart", alpha=1.0)
    mesh1 = build_mesh("classic_dart", alpha=1.0)
    apply_aeroelastic(mesh1, bend_deg=0.0, twist_deg=15.0)
    # Top (+side) and bottom (-side) vertices at same wing station must shift in the same +Y direction
    wing_top = [i for i, w in enumerate(mesh0.elastic_weights) if w > 0.5 and mesh0.normals[i][1] > 0.5]
    wing_bot = [i for i, w in enumerate(mesh0.elastic_weights) if w > 0.5 and mesh0.normals[i][1] < -0.5]
    assert wing_top and wing_bot
    dy_top = np.mean([mesh1.positions[i][1] - mesh0.positions[i][1] for i in wing_top])
    dy_bot = np.mean([mesh1.positions[i][1] - mesh0.positions[i][1] for i in wing_bot])
    assert dy_top * dy_bot > 0.0, f"Opposite skin shifts indicate thickness inflation: dy_top={dy_top}, dy_bot={dy_bot}"
