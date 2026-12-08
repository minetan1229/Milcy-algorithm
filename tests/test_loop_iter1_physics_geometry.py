"""Regression tests for Loop Iteration 1: P0 origami geometry & aero-physics fixes."""

from __future__ import annotations

import math

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver, estimate_lateral_derivatives_from_faces
from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig, ParametricWingSpec
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.domain import SHEET_LENGTH_M


class _SimpleFace:
    def __init__(self, poly3d: list[tuple[float, float, float]]) -> None:
        self.poly3d = poly3d


def test_collar_crease_within_a4_and_pure_paper_pitch_stable() -> None:
    """Folded A4 geometry must not protrude past +148.5mm and pure paper must be pitch-stable."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=2.0, device="cpu")
    cfg = ParametricOrigamiConfig(
        nose=ParametricNoseSpec(fold_count=4, nose_length_ratio=0.28, nose_ballast_g=0.0),
        wing=ParametricWingSpec(elevon_left_deg=2.0, elevon_right_deg=2.0),
    )
    cand = adapter.compile_candidate(cfg, candidate_id="iter1-pure-paper")
    assert cand.metadata["tier0_valid"] is True
    assert cand.geometry is not None
    assert cand.geometry.nose_tip_x_m <= 0.5 * SHEET_LENGTH_M + 1.0e-3
    assert cand.geometry.chord_m <= SHEET_LENGTH_M + 0.02
    assert cand.geometry.keel_height_m < 0.06
    polar = bench.build_polar(cand, speed_mps=8.0, n_span=12, n_chord=6)
    assert polar.valid is True
    assert polar.cm_alpha < 0.0
    # Geometry-scaled damping must not stay stuck at hardcoded -0.95 / -0.50
    assert abs(polar.cm_q) < 0.90
    assert abs(polar.cl_p) < 0.48


def test_ballast_placed_inside_physical_a4_nose() -> None:
    """Nose ballast must shift CG forward while remaining strictly inside the A4 nose envelope."""
    adapter = OrigamiAdapter()
    c0 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=0.0)),
        candidate_id="iter1-b0",
    )
    c1 = adapter.compile_candidate(
        ParametricOrigamiConfig(nose=ParametricNoseSpec(nose_ballast_g=1.2)),
        candidate_id="iter1-b12",
    )
    assert c0.geometry is not None and c1.geometry is not None
    assert c1.geometry.cg_m[0] > c0.geometry.cg_m[0]
    assert c1.geometry.cg_m[0] <= 0.5 * SHEET_LENGTH_M
    assert c1.geometry.cg_m[1] <= 0.0


def test_vlm_keel_skin_drag_and_no_flat_wing_roll_bias() -> None:
    """Adding a vertical keel must increase cd0, and flat wing + low keel must not be roll-stable."""
    wing = [
        _SimpleFace([(0.10, 0.0, -0.10), (-0.10, 0.0, -0.10), (-0.10, 0.0, 0.10), (0.10, 0.0, 0.10)]),
    ]
    keel = [
        _SimpleFace([(0.10, 0.0, 0.0), (-0.10, 0.0, 0.0), (-0.10, -0.04, 0.0), (0.10, -0.04, 0.0)]),
    ]
    vlm = VLMSolver(device="cpu")
    p_wing = vlm.evaluate_mesh(wing, (0.0, 0.0, 0.0), 0.04, 0.20, 0.20, dihedral_deg=0.0)
    p_keel = vlm.evaluate_mesh(wing + keel, (0.0, 0.0, 0.0), 0.04, 0.20, 0.20, dihedral_deg=0.0)
    assert p_keel.cd0 > p_wing.cd0

    cn_b, _, cl_b = estimate_lateral_derivatives_from_faces(
        wing + keel, cg_m=(0.0, 0.0, 0.0), ref_area_m2=0.04, ref_span_m=0.20, dihedral_deg=0.0
    )
    # Low keel below CG on a flat wing is roll-destabilizing (cl_beta >= 0)
    assert cl_b >= 0.0
    assert math.isfinite(cn_b)


def test_steep_nose_dive_marked_crashed() -> None:
    """A steep nose-down lawn-dart impact (>45 deg pitch) must be flagged as crashed."""
    sim = LightweightFlight6DoF(device="cpu")
    polar = VLMPolar(
        cl0=-0.2,
        cl_alpha=1.5,
        cm0=-0.12,
        cm_alpha=-0.25,
        cd0=0.03,
        induced_k=0.35,
        cl_max=1.1,
        stall_alpha_deg=18.0,
        panel_count=32,
        ref_area_m2=0.025,
        ref_chord_m=0.25,
        ref_span_m=0.16,
        static_margin_norm=0.5,
        valid=True,
    )
    res = sim.simulate(polar, mass_kg=0.008, launch_speed_mps=9.0, launch_pitch_deg=-55.0, duration_s=3.0)
    assert res.crashed is True


def test_uncut_a4_corner_and_collar_hit_top_edge() -> None:
    """Corner and collar creases must hit the A4 top edge (v=1.0) so an uncut sheet never tears at the nose."""
    adapter = OrigamiAdapter()
    for nr in (0.22, 0.30, 0.40, 0.55):
        cfg = ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=3, nose_length_ratio=nr))
        cand = adapter.compile_candidate(cfg, candidate_id=f"uncut-{nr:.2f}")
        assert cand.raw_genome is not None
        for step in cand.raw_genome.steps:
            if step.label in ("corner_l", "collar_l"):
                v_top = max(step.crease_line[0][1], step.crease_line[1][1])
                assert v_top >= 0.999, f"{step.label} for nr={nr} meets centerline below top edge (v={v_top:.4f})"


def test_stall_and_zoom_gate_penalizes_zoom_climb() -> None:
    """Zoom-climbing >2m above a level 1.5m throw must be strongly penalized to prevent pitch-up stall."""
    from milcy.aero.benchmark import stall_and_zoom_factor

    polar_ok = VLMPolar(
        cl0=0.0, cl_alpha=1.5, cm0=0.015, cm_alpha=-0.15, cd0=0.025, induced_k=0.35,
        cl_max=1.1, stall_alpha_deg=18.0, panel_count=32, ref_area_m2=0.025,
        ref_chord_m=0.28, ref_span_m=0.17, static_margin_norm=0.3, valid=True,
    )
    f_clean = stall_and_zoom_factor(polar_ok, low_max_alt_m=1.55, mid_max_alt_m=1.70, launch_alt_m=1.5)
    f_zoom = stall_and_zoom_factor(polar_ok, low_max_alt_m=1.85, mid_max_alt_m=3.83, launch_alt_m=1.5)
    assert f_clean > 0.95
    assert f_zoom < 0.25


def test_iss302_area_weighted_centroid_3d_scalar_matches_reference_all_cases() -> None:
    """ISS-302: scalar area_weighted_centroid_3d must match NumPy reference (<=1e-15) across normal, degenerate, high-AR, and ndarray inputs."""
    import numpy as np
    from milcy.interfaces import ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter
    from milcy.origami.geometry_utils import area_weighted_centroid_3d

    def _ref(poly):
        if len(poly) < 3:
            return (0.0, 0.0, 0.0), 0.0
        p0 = np.asarray(poly[0], dtype=np.float64)
        total_a = 0.0
        moment = np.zeros(3, dtype=np.float64)
        for k in range(1, len(poly) - 1):
            p1 = np.asarray(poly[k], dtype=np.float64)
            p2 = np.asarray(poly[k + 1], dtype=np.float64)
            area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            if area > 1.0e-15:
                total_a += area
                moment += area * ((p0 + p1 + p2) / 3.0)
        if total_a <= 1.0e-15:
            return (0.0, 0.0, 0.0), 0.0
        c = moment / total_a
        return (float(c[0]), float(c[1]), float(c[2])), total_a

    # 1. Real compiled origami faces
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="iss302-ref")
    polys = [f.poly3d for f in getattr(cand, "_folded_cache")[1].faces]
    assert len(polys) >= 4
    for poly in polys:
        c_got, a_got = area_weighted_centroid_3d(poly)
        c_exp, a_exp = _ref(poly)
        assert abs(a_got - a_exp) <= 1.0e-15
        assert max(abs(c_got[d] - c_exp[d]) for d in range(3)) <= 1.0e-15

    # 2. Degenerate polygons (<3 vertices, collinear, zero-area, sub-threshold sliver)
    degen_cases = [
        [],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)],
        [(0.1, 0.2, 0.3), (0.1, 0.2, 0.3), (0.1, 0.2, 0.3)],
        [(0.0, 0.0, 0.0), (1.0e-8, 0.0, 0.0), (0.0, 1.0e-8, 0.0)],
    ]
    for poly in degen_cases:
        assert area_weighted_centroid_3d(poly) == ((0.0, 0.0, 0.0), 0.0)

    # 3. High-aspect-ratio strip & numpy ndarray (np.float64) input
    high_ar = np.array(
        [
            [0.0, 0.01, 0.0],
            [0.297, 0.01, 0.0],
            [0.297, 0.01, 1.0e-4],
            [0.0, 0.01, 1.0e-4],
        ],
        dtype=np.float64,
    )
    c_got, a_got = area_weighted_centroid_3d(high_ar)  # type: ignore[arg-type]
    c_exp, a_exp = _ref(high_ar)
    assert isinstance(a_got, float) and all(isinstance(v, float) for v in c_got)
    assert abs(a_got - a_exp) <= 1.0e-15
    assert max(abs(c_got[d] - c_exp[d]) for d in range(3)) <= 1.0e-15


def test_iss103_shallow_x_crossing_and_1mm_piercing_detected_without_normal_false_positives() -> None:
    """ISS-103: shallow-angle X-crossings (0.5/3.0 deg) and 1mm piercing must be caught with zero normal FPs."""
    import math
    from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, _TIER0_LAYER_ALPHA
    from milcy.origami.domain import FoldedFace, _face_normal
    from milcy.origami.genome import adjacent_panel_pairs, detect_penetrations, separated_polygons
    from milcy.origami.geometry_utils import panels_intersect_3d

    poly_a = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.0, 0.1), (0.0, 0.0, 0.1)]
    na = (0.0, 1.0, 0.0)
    fa = FoldedFace(1, poly_a, na, na, 0, "a", "a", None, (0.1, 0.0, 0.05), 0.02)

    # 1. 0.5 deg X-crossing caught by panels_intersect_3d
    th05 = math.radians(0.5)
    poly_b05 = [
        (0.0, -0.1 * math.sin(th05), 0.02),
        (0.2, 0.1 * math.sin(th05), 0.02),
        (0.2, 0.1 * math.sin(th05), 0.08),
        (0.0, -0.1 * math.sin(th05), 0.08),
    ]
    nb05 = (-math.sin(th05), math.cos(th05), 0.0)
    assert panels_intersect_3d(poly_a, na, poly_b05, nb05) is True

    # 2. 3.0 deg X-crossing caught by detect_penetrations
    th3 = math.radians(3.0)
    poly_b3 = [
        (0.0, -0.1 * math.sin(th3), 0.02),
        (0.2, 0.1 * math.sin(th3), 0.02),
        (0.2, 0.1 * math.sin(th3), 0.08),
        (0.0, -0.1 * math.sin(th3), 0.08),
    ]
    nb3 = (-math.sin(th3), math.cos(th3), 0.0)
    fb3 = FoldedFace(2, poly_b3, nb3, nb3, 0, "b", "b", None, (0.1, 0.0, 0.05), 0.012)
    assert len(detect_penetrations([fa, fb3])) == 1

    # 3. 1mm-per-side piercing caught by detect_penetrations
    poly_b10 = [(0.09, -0.001, 0.02), (0.11, 0.001, 0.02), (0.11, 0.001, 0.08), (0.09, -0.001, 0.08)]
    nb10 = _face_normal(poly_b10)
    fb10 = FoldedFace(3, poly_b10, nb10, nb10, 0, "c", "c", None, (0.1, 0.0, 0.05), 0.001)
    assert len(detect_penetrations([fa, fb10])) == 1

    # 4. Separated parallel panel rejected cleanly (early O(|V|) plane-side rejection)
    poly_sep = [(0.0, 0.002, 0.0), (0.2, 0.002, 0.0), (0.2, 0.002, 0.1), (0.0, 0.002, 0.1)]
    fb_sep = FoldedFace(4, poly_sep, na, na, 0, "d", "d", None, (0.1, 0.002, 0.05), 0.02)
    assert panels_intersect_3d(poly_a, na, poly_sep, na) is False
    assert len(detect_penetrations([fa, fb_sep])) == 0

    # 5. Zero false positives on canonical fc=3..6 origami configs
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cand = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc)), f"iss103-fc{fc}")
        assert cand.metadata["tier0_valid"] is True
        folded = getattr(cand, "_folded_cache")[1]
        hits = detect_penetrations(
            folded.faces,
            adjacency=adjacent_panel_pairs(folded.pattern),
            polygons=separated_polygons(folded, alpha=_TIER0_LAYER_ALPHA),
        )
        assert hits == []


def test_iss104_hinge_layer_cyrus_beck_catches_between_samples_and_ignores_boundary_contact() -> None:
    """ISS-104: Cyrus-Beck clipping must catch mid-layer piercings between {0.2,0.5,0.8} without boundary FPs."""
    from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, detect_hinge_layer_penetrations
    from milcy.origami.domain import CreaseLink, CreasePattern, Face, FoldedFace, LayerAssignment, assign_layers

    poly_a = [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.0, 0.05), (0.0, 0.0, 0.05)]
    poly_b = [(0.0, 0.0, 0.05), (0.2, 0.0, 0.05), (0.2, 0.0, 0.0), (0.0, 0.0, 0.0)]
    poly_c_ccw = [(0.05, 0.0, 0.01), (0.09, 0.0, 0.01), (0.09, 0.0, 0.09), (0.05, 0.0, 0.09)]
    pf_a = Face(0, poly_a, None, "a", 0, "a", links=[CreaseLink("h", (0.0, 0.0, 0.05), (0.2, 0.0, 0.05), 1)])
    pf_b = Face(1, poly_b, 0, "b", 1, "b", links=[CreaseLink("h", (0.0, 0.0, 0.05), (0.2, 0.0, 0.05), 0)])

    # 1. Both CCW and reversed CW winding of pierced mid-layer face C (t in [0.25, 0.45]) must be detected
    for poly_c in (poly_c_ccw, list(reversed(poly_c_ccw))):
        pf_c = Face(2, poly_c, None, "c", 0, "c", links=[])
        pat = CreasePattern("t", "t", [pf_a, pf_b, pf_c], [], [])
        ff = [
            FoldedFace(0, poly_a, (0, 1, 0), (0, 1, 0), 0, "a", "a", None, (0.1, 0, 0.025), 0.01),
            FoldedFace(1, poly_b, (0, -1, 0), (0, -1, 0), 1, "b", "b", 0, (0.1, 0, 0.025), 0.01),
            FoldedFace(2, poly_c, (0, 1, 0), (0, 1, 0), 0, "c", "c", None, (0.07, 0, 0.05), 0.0032),
        ]
        layers = LayerAssignment(index={0: 0, 2: 1, 1: 2}, reference={0: (0, 1, 0), 1: (0, 1, 0), 2: (0, 1, 0)}, max_layers=3)
        hits = detect_hinge_layer_penetrations(pat, ff, layers)
        assert len(hits) == 1 and hits[0]["pierced_face"] == 2

    # 2. Boundary-only edge contact (face C lies strictly in z >= 0.05 touching hinge z=0.05) -> 0 hits
    poly_touch = [(0.05, 0.0, 0.05), (0.09, 0.0, 0.05), (0.09, 0.0, 0.09), (0.05, 0.0, 0.09)]
    pf_t = Face(2, poly_touch, None, "c", 0, "c", links=[])
    pat_t = CreasePattern("t", "t", [pf_a, pf_b, pf_t], [], [])
    ff_t = [
        FoldedFace(0, poly_a, (0, 1, 0), (0, 1, 0), 0, "a", "a", None, (0.1, 0, 0.025), 0.01),
        FoldedFace(1, poly_b, (0, -1, 0), (0, -1, 0), 1, "b", "b", 0, (0.1, 0, 0.025), 0.01),
        FoldedFace(2, poly_touch, (0, 1, 0), (0, 1, 0), 0, "c", "c", None, (0.07, 0, 0.07), 0.0016),
    ]
    layers_t = LayerAssignment(index={0: 0, 2: 1, 1: 2}, reference={0: (0, 1, 0), 1: (0, 1, 0), 2: (0, 1, 0)}, max_layers=3)
    assert detect_hinge_layer_penetrations(pat_t, ff_t, layers_t) == []

    # 3. Zero false positives on canonical fc=3..6 origami configs
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cand = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc)), f"iss104-fc{fc}")
        assert cand.metadata["tier0_valid"] is True
        folded = getattr(cand, "_folded_cache")[1]
        assert detect_hinge_layer_penetrations(folded.pattern, folded.faces, assign_layers(folded.faces)) == []


def test_iss105_flat_fold_does_not_silently_flip_v_fold_and_exposes_hinge_penetration() -> None:
    """ISS-105: folding bottom layer up (+y) through an uncut upper layer must preserve +v_fold and trigger hinge penetration."""
    from milcy.interfaces import ParametricNoseSpec, ParametricOrigamiConfig
    from milcy.origami.adapter import OrigamiAdapter, detect_hinge_layer_penetrations
    from milcy.origami.domain import Crease, _fold_faces, assign_layers, compile_creases

    sheet = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    creases = [
        Crease(key="f1", p0=(0.5, 0.0), p1=(0.5, 1.0), angle_deg=180.0, side=1, up=True, level=1, set_group="top"),
        Crease(
            key="f2", p0=(0.0, 0.5), p1=(1.0, 0.5), angle_deg=180.0, side=1, up=True, level=2,
            groups=("base",), set_group="base_folded",
        ),
    ]
    pat = compile_creases(creases, sheet=sheet, alpha=1.0)
    ff = _fold_faces(pat)
    lay = assign_layers(ff)
    by_grp = {f.group: f for f in ff}
    assert by_grp["base_folded"].stack_axis[1] > 0.99
    assert lay.index[by_grp["base_folded"].fid] < lay.index[by_grp["top"].fid] < lay.index[by_grp["base"].fid]
    hits = detect_hinge_layer_penetrations(pat, ff, lay)
    assert len(hits) == 1 and hits[0]["pierced_group"] == "top"

    # Canonical fc=3..6 origami configs remain unaffected
    adapter = OrigamiAdapter()
    for fc in (3, 4, 5, 6):
        cand = adapter.compile_candidate(ParametricOrigamiConfig(nose=ParametricNoseSpec(fold_count=fc)), f"iss105-fc{fc}")
        assert cand.metadata["tier0_valid"] is True
        folded = getattr(cand, "_folded_cache")[1]
        assert detect_hinge_layer_penetrations(folded.pattern, folded.faces, assign_layers(folded.faces)) == []


def test_iss107_part_a_elevons_never_pierce_centerline_at_high_dihedral_and_large_deflection() -> None:
    """ISS-107 Part A: left/right elevons must never cross z=0 and pierce each other at large dihedral + elevon."""
    from milcy.interfaces import ParametricOrigamiConfig, ParametricWingSpec
    from milcy.origami.adapter import OrigamiAdapter, detect_strict_self_intersections
    from milcy.origami.genome import adjacent_panel_pairs, separated_polygons

    adapter = OrigamiAdapter()
    for dih in (3.5, 10.0, 15.0):
        for el_deg in (10.0, 15.0):
            cfg = ParametricOrigamiConfig(
                wing=ParametricWingSpec(
                    has_winglet=False,
                    dihedral_deg=dih,
                    elevon_left_deg=el_deg,
                    elevon_right_deg=el_deg,
                )
            )
            cand = adapter.compile_candidate(cfg, candidate_id=f"iss107-d{dih}-e{el_deg}")
            assert cand.metadata["tier0_valid"] is True, f"dih={dih}, el={el_deg}: {cand.metadata.get('tier0_reasons')}"
            folded = getattr(cand, "_folded_cache")[1]
            el_faces = [f for f in folded.faces if f.group == "elevon_l"]
            er_faces = [f for f in folded.faces if f.group == "elevon_r"]
            assert el_faces and er_faces
            assert max(pt[2] for f in el_faces for pt in f.poly3d) <= -1.0e-5 + 1.0e-9
            assert min(pt[2] for f in er_faces for pt in f.poly3d) >= 1.0e-5 - 1.0e-9
            adj = adjacent_panel_pairs(folded.pattern)
            hits = detect_strict_self_intersections(folded.faces, adjacency=adj, polygons=separated_polygons(folded, alpha=0.30))
            assert hits == []
