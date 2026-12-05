"""OrigamiAdapter: Lossless conversion to OrigamiGenome and strict Tier 0 filter.
Navigation Guide:
  - Entry point: OrigamiAdapter.compile_candidate() -> AircraftCandidate (3D faces + AirframeGeometry)
  - Tier 0 gate: validate_tier0() (strict 3D self-intersection, grip clearance, foldability, silhouette area)
  - Mass/inertia: _compute_mesh_inertia_tensor() (full 3x3 inertia tensor + nose ballast)
  - Called by: milcy/origami/mcts.py, milcy/search/engine.py, milcy/trim/nelder_mead.py, milcy/cli.py, tools/*
"""

from __future__ import annotations

import math
import uuid
import numpy as np
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from milcy.interfaces import (
    MAX_FOLD_STEPS,
    MIN_FOLD_STEPS,
    PAPER_MODE_CLIP_BALLAST,
    PAPER_MODE_PURE_A4_80GSM,
    PURE_A4_MAX_GSM,
    PURE_A4_MIN_GSM,
    VALID_PAPER_MODES,
    AircraftCandidate,
    AirframeGeometry,
    ParametricOrigamiConfig,
)
from milcy.origami.domain import MAX_PAPER_GSM, MIN_PAPER_GSM, FoldedFace, Vec3, check_justin_non_crossing
from milcy.origami.genome import (
    GripThresholds,
    OrigamiGenome,
    point_in_polygon3d,
    separated_polygons,
    adjacent_panel_pairs,
    detect_penetrations,
    evaluate_grip,
    fold_genome,
)
from milcy.origami.compiler import (
    ParametricOrigamiCompiler,
    validate_crease_pattern_physics,
)


def _segment_pierces_polygon_3d(
    p0: Vec3,
    p1: Vec3,
    polygon: Sequence[Vec3],
    normal: Vec3,
    eps: float = 1.0e-6,
) -> bool:
    """Return True if segment (p0, p1) strictly pierces the interior of planar polygon."""
    if len(polygon) < 3:
        return False
    origin = polygon[0]
    d0 = (
        normal[0] * (p0[0] - origin[0])
        + normal[1] * (p0[1] - origin[1])
        + normal[2] * (p0[2] - origin[2])
    )
    d1 = (
        normal[0] * (p1[0] - origin[0])
        + normal[1] * (p1[1] - origin[1])
        + normal[2] * (p1[2] - origin[2])
    )
    if (d0 >= -eps and d1 >= -eps) or (d0 <= eps and d1 <= eps):
        return False
    denom = d0 - d1
    if abs(denom) <= 1.0e-12:
        return False
    t = d0 / denom
    if t <= 1.0e-4 or t >= 1.0 - 1.0e-4:
        return False
    hit_pt: Vec3 = (
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    )
    return point_in_polygon3d(hit_pt, polygon, normal, eps)


def detect_strict_self_intersections(
    faces: Sequence[FoldedFace],
    adjacency: Optional[Iterable[Tuple[int, int]]] = None,
    tolerance: float = 1.0e-6,
    polygons: Optional[Dict[int, List[Vec3]]] = None,
) -> List[Dict[str, Any]]:
    """Unified strict 3D self-intersection detection (Möller-Trumbore + coplanar SAT, eps=1e-6)."""
    return detect_penetrations(
        faces,
        adjacency=adjacency,
        tolerance=tolerance,
        polygons=polygons,
    )


def _compute_true_silhouette_area_m2(
    faces: Sequence[FoldedFace],
    cell_m: float = 1.5e-3,
) -> float:
    """Compute non-overlapping horizontal (x-z) silhouette planform area via scanline."""
    if not faces:
        return 0.0
    xs: List[float] = []
    zs: List[float] = []
    polys: List[List[Tuple[float, float]]] = []
    for face in faces:
        if len(face.poly3d) < 3:
            continue
        p2 = [(float(pt[0]), float(pt[2])) for pt in face.poly3d]
        polys.append(p2)
        for px, pz in p2:
            xs.append(px)
            zs.append(pz)

    if not polys:
        return 0.0

    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    nx = max(1, min(400, int(math.ceil((max_x - min_x) / cell_m))))
    nz = max(1, min(400, int(math.ceil((max_z - min_z) / cell_m))))
    dx = max((max_x - min_x) / nx, 1.0e-6)
    dz = max((max_z - min_z) / nz, 1.0e-6)

    covered_cells = 0
    for row in range(nz):
        z_line = min_z + (row + 0.5) * dz
        intervals: List[Tuple[float, float]] = []
        for poly in polys:
            crossings: List[float] = []
            m = len(poly)
            for k in range(m):
                ax, az = poly[k]
                bx, bz = poly[(k + 1) % m]
                if (az <= z_line < bz) or (bz <= z_line < az):
                    t = (z_line - az) / (bz - az)
                    crossings.append(ax + t * (bx - ax))
            if len(crossings) >= 2:
                crossings.sort()
                for idx in range(0, len(crossings) - 1, 2):
                    intervals.append((crossings[idx], crossings[idx + 1]))

        if not intervals:
            continue

        intervals.sort()
        merged_lo, merged_hi = intervals[0]
        row_len = 0.0
        for lo, hi in intervals[1:]:
            if lo <= merged_hi:
                merged_hi = max(merged_hi, hi)
            else:
                row_len += max(0.0, merged_hi - merged_lo)
                merged_lo, merged_hi = lo, hi
        row_len += max(0.0, merged_hi - merged_lo)
        covered_cells += int(round(row_len / dx))

    return max(1.0e-5, covered_cells * dx * dz)


def _compute_mesh_inertia_tensor(
    faces: Sequence[Any],
    mass_kg: float,
    cg_m: Tuple[float, float, float],
) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[float, float, float]]]:
    """Compute full 3x3 inertia tensor (diag=(Ixx,Iyy,Izz), products=(Ixy,Ixz,Iyz)) about cg_m.

    Follows the standard symmetric inertia tensor convention:
        I_ii = int (r^2 - x_i^2) dm,   I_ij = -int (x_i * x_j) dm  (i != j).
    """
    if not faces or mass_kg <= 0.0:
        return None, None
    cg = np.asarray(cg_m, dtype=float)
    tri_areas: List[float] = []
    tri_m2: List[Tuple[float, float, float, float, float, float]] = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        v0 = arr[0] - cg
        for k in range(1, len(arr) - 1):
            v1 = arr[k] - cg
            v2 = arr[k + 1] - cg
            area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
            if area <= 1.0e-12:
                continue
            # Exact second moments of a uniform triangle about cg
            xx = (v0[0]*v0[0] + v1[0]*v1[0] + v2[0]*v2[0] + v0[0]*v1[0] + v1[0]*v2[0] + v2[0]*v0[0]) / 6.0
            yy = (v0[1]*v0[1] + v1[1]*v1[1] + v2[1]*v2[1] + v0[1]*v1[1] + v1[1]*v2[1] + v2[1]*v0[1]) / 6.0
            zz = (v0[2]*v0[2] + v1[2]*v1[2] + v2[2]*v2[2] + v0[2]*v1[2] + v1[2]*v2[2] + v2[2]*v0[2]) / 6.0
            xy = (
                2.0 * (v0[0]*v0[1] + v1[0]*v1[1] + v2[0]*v2[1])
                + v0[0]*v1[1] + v1[0]*v0[1]
                + v1[0]*v2[1] + v2[0]*v1[1]
                + v2[0]*v0[1] + v0[0]*v2[1]
            ) / 12.0
            xz = (
                2.0 * (v0[0]*v0[2] + v1[0]*v1[2] + v2[0]*v2[2])
                + v0[0]*v1[2] + v1[0]*v0[2]
                + v1[0]*v2[2] + v2[0]*v1[2]
                + v2[0]*v0[2] + v0[0]*v2[2]
            ) / 12.0
            yz = (
                2.0 * (v0[1]*v0[2] + v1[1]*v1[2] + v2[1]*v2[2])
                + v0[1]*v1[2] + v1[1]*v0[2]
                + v1[1]*v2[2] + v2[1]*v1[2]
                + v2[1]*v0[2] + v0[1]*v2[2]
            ) / 12.0
            tri_areas.append(area)
            tri_m2.append((float(xx), float(yy), float(zz), float(xy), float(xz), float(yz)))
    total_area = sum(tri_areas)
    if total_area <= 1.0e-12:
        return None, None
    ixx = iyy = izz = 0.0
    ixy = ixz = iyz = 0.0
    for area, (xx, yy, zz, xy, xz, yz) in zip(tri_areas, tri_m2):
        mk = mass_kg * (area / total_area)
        ixx += mk * (yy + zz)
        iyy += mk * (xx + zz)
        izz += mk * (xx + yy)
        ixy -= mk * xy
        ixz -= mk * xz
        iyz -= mk * yz
    return (max(ixx, 1.0e-7), max(iyy, 1.0e-7), max(izz, 1.0e-7)), (float(ixy), float(ixz), float(iyz))


def _compute_mesh_inertia_diag(
    faces: Sequence[Any],
    mass_kg: float,
    cg_m: Tuple[float, float, float],
) -> Optional[Tuple[float, float, float]]:
    """Compute diagonal inertia (Ixx, Iyy, Izz) about cg_m from folded 3D triangles."""
    diag, _ = _compute_mesh_inertia_tensor(faces, mass_kg, cg_m)
    return diag


def check_uncut_continuity(pattern: Any, adjacency: Optional[Sequence[Tuple[int, int]]] = None, max_gap_m: float = 1.0e-3, direct_link_max_gap_m: float = 2.0e-4, allow_elevon_slit: bool = False) -> Tuple[bool, float, List[Tuple[str, str, float, float]]]:
    """O(|E_links|) strict 3D seam continuity check along shared flat-sheet edges (zero slit exemptions)."""
    _ = allow_elevon_slit  # Retained in signature for caller compatibility; uncut continuity is always strictly enforced.
    non_coplanar = int(getattr(pattern, "non_coplanar_cuts", 0) or 0)
    faces = list(pattern.faces) if hasattr(pattern, "faces") else list(pattern)
    if len(faces) < 2:
        return (non_coplanar == 0), 0.0, ([("non_coplanar_cut", "axis_mismatch", float(non_coplanar), 0.0)] if non_coplanar > 0 else [])
    by_id = {f.fid: idx for idx, f in enumerate(faces)}
    adj_pairs = list(adjacency) if adjacency is not None else adjacent_panel_pairs(pattern)
    direct = {(min(f.fid, lk.neighbour_fid), max(f.fid, lk.neighbour_fid)) for f in faces for lk in getattr(f, "links", ()) if lk.neighbour_fid >= 0}
    face_edges: List[List[Tuple[float, float, float, float, float, float, float, Vec3, Vec3]]] = []
    for f in faces:
        poly, r, t = getattr(f, "poly3d", ()), getattr(f, "rot", None), getattr(f, "trans", None)
        if len(poly) < 2 or r is None or t is None:
            face_edges.append([])
            continue
        pts = [(r[0][0]*(p[0]-t[0])+r[1][0]*(p[1]-t[1])+r[2][0]*(p[2]-t[2]), r[0][2]*(p[0]-t[0])+r[1][2]*(p[1]-t[1])+r[2][2]*(p[2]-t[2])) for p in poly]
        n_pts = len(pts)
        edges_i: List[Tuple[float, float, float, float, float, float, float, Vec3, Vec3]] = []
        for k in range(n_pts):
            kn = (k + 1) % n_pts
            la = math.hypot(pts[kn][0] - pts[k][0], pts[kn][1] - pts[k][1])
            if la > 1.0e-6:
                edges_i.append((
                    pts[k][0], pts[k][1], pts[kn][0], pts[kn][1],
                    (pts[kn][0] - pts[k][0]) / la, (pts[kn][1] - pts[k][1]) / la, la,
                    poly[k], poly[kn],
                ))
        face_edges.append(edges_i)
    worst_gap, viols = 0.0, []
    for fid_i, fid_j in adj_pairs:
        i, j = by_id.get(fid_i), by_id.get(fid_j)
        if i is None or j is None:
            continue
        fi, fj = faces[i], faces[j]
        gi, gj = str(getattr(fi, "group", "")), str(getattr(fj, "group", ""))
        is_dir = (min(fid_i, fid_j), max(fid_i, fid_j)) in direct
        thresh = direct_link_max_gap_m if is_dir else max_gap_m
        matched_edge = False
        for a0x, a0z, _, _, dx, dz, la, a3_0, a3_1 in face_edges[i]:
            for b0x, b0z, b1x, b1z, _, _, _, b3_0, b3_1 in face_edges[j]:
                if abs(dx*(b0z-a0z)-dz*(b0x-a0x)) > 1.0e-5 or abs(dx*(b1z-a0z)-dz*(b1x-a0x)) > 1.0e-5:
                    continue
                t0, t1 = dx*(b0x-a0x)+dz*(b0z-a0z), dx*(b1x-a0x)+dz*(b1z-a0z)
                lo, hi = max(0.0, min(t0, t1)), min(la, max(t0, t1))
                if hi - lo <= 5.0e-4 or abs(t1 - t0) <= 1.0e-9:
                    continue
                matched_edge = True
                pm = 0.0
                for s in (lo, hi):
                    ua = s / la
                    ub = (s - t0) / (t1 - t0)
                    pi_x = a3_0[0] + ua * (a3_1[0] - a3_0[0])
                    pi_y = a3_0[1] + ua * (a3_1[1] - a3_0[1])
                    pi_z = a3_0[2] + ua * (a3_1[2] - a3_0[2])
                    pj_x = b3_0[0] + ub * (b3_1[0] - b3_0[0])
                    pj_y = b3_0[1] + ub * (b3_1[1] - b3_0[1])
                    pj_z = b3_0[2] + ub * (b3_1[2] - b3_0[2])
                    dist = math.sqrt((pi_x - pj_x) ** 2 + (pi_y - pj_y) ** 2 + (pi_z - pj_z) ** 2)
                    if dist > pm:
                        pm = dist
                worst_gap = max(worst_gap, pm)
                if pm > thresh:
                    viols.append((gi, gj, (hi - lo) * 1000.0, pm * 1000.0))
        if not matched_edge and fi.poly3d and fj.poly3d:
            min_v_dist = min(
                math.sqrt((pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 + (pa[2] - pb[2]) ** 2)
                for pa in fi.poly3d
                for pb in fj.poly3d
            )
            if min_v_dist > thresh:
                worst_gap = max(worst_gap, min_v_dist)
                viols.append((gi, gj, 0.0, min_v_dist * 1000.0))
    if non_coplanar > 0:
        viols.append(("non_coplanar_cut", "axis_mismatch", float(non_coplanar), 0.0))
    return (len(viols) == 0), worst_gap, viols


def extract_airframe_geometry(
    geometry_obj: Any,
    step_count: int = 20,
    default_mass_kg: float = 0.005,
    thickness_limit_ok: bool = True,
    flat_foldable_ok: bool = True,
) -> AirframeGeometry:
    """Extract physical dimensions, true silhouette planform, and penetration counts."""
    if geometry_obj is None:
        return AirframeGeometry(
            mass_kg=default_mass_kg,
            wing_area_m2=0.015,
            wingspan_m=0.18,
            chord_m=0.12,
            aspect_ratio=2.16,
            cg_m=(0.08, 0.0, 0.005),
            keel_height_m=0.0,
            keel_length_m=0.0,
            keel_layers=0,
            step_count=step_count,
            planform_area_m2=0.015,
            planform_aspect_ratio=2.16,
            penetrations=999,
            fold_valid=False,
            thickness_limit_ok=thickness_limit_ok,
            flat_foldable_ok=flat_foldable_ok,
            nose_tip_x_m=0.1485,
        )

    if hasattr(geometry_obj, "mass_kg"):
        mass = float(getattr(geometry_obj, "mass_kg", default_mass_kg))
        wing_area = float(getattr(geometry_obj, "wing_area_m2", 0.015))
        span = float(getattr(geometry_obj, "span_m", 0.18))
        chord = float(getattr(geometry_obj, "chord_m", 0.12))
        cg = getattr(geometry_obj, "cg", (0.08, 0.0, 0.005))
        cg_tuple = (float(cg[0]), float(cg[1]), float(cg[2]))
    elif isinstance(geometry_obj, dict):
        mass = float(geometry_obj.get("mass_kg", default_mass_kg))
        wing_area = float(geometry_obj.get("wing_area_m2", 0.015))
        span = float(geometry_obj.get("span_m", 0.18))
        chord = float(geometry_obj.get("chord_m", 0.12))
        cg = geometry_obj.get("cg", [0.08, 0.0, 0.005])
        cg_tuple = (float(cg[0]), float(cg[1]), float(cg[2]))
    else:
        raise ValueError(f"Unexpected geometry_obj type: {type(geometry_obj)}")

    nose_tip_x = 0.1485
    penetrations_count = 0
    planform_area = max(1.0e-5, float(getattr(geometry_obj, "planform_area_m2", 0.0)))
    fold_valid = True
    keel_height = 0.0
    keel_length = 0.0
    keel_layers = 0
    inertia_diag: Optional[Tuple[float, float, float]] = None
    inertia_products: Optional[Tuple[float, float, float]] = None

    if hasattr(geometry_obj, "faces") and hasattr(geometry_obj, "pattern"):
        faces = geometry_obj.faces
        if faces:
            nose_tip_x = max(float(pt[0]) for f in faces for pt in f.poly3d)
            planform_area = _compute_true_silhouette_area_m2(faces)
            inertia_diag, inertia_products = _compute_mesh_inertia_tensor(faces, mass, cg_tuple)
            adj = adjacent_panel_pairs(geometry_obj.pattern)
            sep_polys = separated_polygons(geometry_obj, alpha=1.0)
            strict_hits = detect_strict_self_intersections(faces, adjacency=adj, polygons=sep_polys)
            setattr(geometry_obj, "_strict_penetrations_cache", strict_hits)
            penetrations_count = len(strict_hits)
            layers_info = getattr(geometry_obj, "layers", None)
            if layers_info is not None:
                if bool(getattr(layers_info, "has_cycle", False)):
                    fold_valid = False
                if int(getattr(layers_info, "crease_trapping_violations", 0)) > 0:
                    fold_valid = False
                if check_justin_non_crossing(faces, geometry_obj.pattern, layers_info):
                    fold_valid = False
            if not check_uncut_continuity(geometry_obj.pattern, adjacency=adj)[0]:
                fold_valid = False
            if float(getattr(geometry_obj.pattern, "max_elevon_edge_strain", 0.0)) > 0.05:
                fold_valid = False
            try:
                report = evaluate_grip(geometry_obj, penetrations=strict_hits)
                setattr(geometry_obj, "_default_grip_report_cache", report)
                keel_height = float(report.grip_height_m)
                keel_length = float(report.grip_length_m)
                keel_layers = int(report.grip_layers)
                setattr(geometry_obj, "_grip_cg_layers", int(getattr(report, "grip_cg_layers", 0)))
                if any(r in ("no-central-section", "no-grip", "grip-too-shallow", "grip-too-short") for r in report.reasons):
                    fold_valid = False
            except Exception:
                keel_height = 0.0
                keel_length = 0.0
                keel_layers = 0
                fold_valid = False
        else:
            keel_height = 0.0
            keel_length = 0.0
            keel_layers = 0
            fold_valid = False

    if planform_area <= 1.0e-5:
        planform_area = max(1.0e-5, min(wing_area, span * chord * 0.65))
    planform_ar = (span * span) / planform_area
    aspect_ratio = planform_ar

    return AirframeGeometry(
        mass_kg=mass,
        wing_area_m2=wing_area,
        wingspan_m=span,
        chord_m=chord,
        aspect_ratio=aspect_ratio,
        cg_m=cg_tuple,
        keel_height_m=keel_height,
        keel_length_m=keel_length,
        keel_layers=keel_layers,
        step_count=step_count,
        planform_area_m2=planform_area,
        planform_aspect_ratio=planform_ar,
        penetrations=penetrations_count,
        fold_valid=fold_valid,
        thickness_limit_ok=thickness_limit_ok,
        flat_foldable_ok=flat_foldable_ok,
        nose_tip_x_m=nose_tip_x,
        inertia_kg_m2=inertia_diag,
        inertia_products_kg_m2=inertia_products,
    )



def _validate_config_params(config: ParametricOrigamiConfig) -> Tuple[List[str], List[str]]:
    """Validate finiteness and physical range bounds of all ParametricOrigamiConfig numeric fields.

    Returns:
        (nonfinite_reasons, range_reasons)
    """
    nonfinite_reasons: List[str] = []
    range_reasons: List[str] = []

    def _check_finite(name: str, val: Any) -> Optional[float]:
        if val is None or isinstance(val, bool):
            nonfinite_reasons.append(f"Invalid non-numeric config field {name}: {val!r}")
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError):
            nonfinite_reasons.append(f"Invalid non-numeric config field {name}: {val!r}")
            return None
        if not math.isfinite(fv):
            nonfinite_reasons.append(f"Non-finite config field {name}: {val!r}")
            return None
        return fv

    nose = getattr(config, "nose", None)
    keel = getattr(config, "keel", None)
    wing = getattr(config, "wing", None)
    if nose is None or keel is None or wing is None:
        nonfinite_reasons.append("Missing required config section (nose/keel/wing)")
        return nonfinite_reasons, range_reasons

    fc = _check_finite("nose.fold_count", getattr(nose, "fold_count", None))
    _check_finite("nose.taper_ratio", getattr(nose, "taper_ratio", None))
    _check_finite("nose.nose_length_ratio", getattr(nose, "nose_length_ratio", None))
    ballast = _check_finite("nose.nose_ballast_g", getattr(nose, "nose_ballast_g", None))
    fold_angles = getattr(nose, "fold_angles_deg", ())
    if fold_angles is not None:
        if not isinstance(fold_angles, (tuple, list)):
            nonfinite_reasons.append(
                f"Invalid non-sequence config field nose.fold_angles_deg: {fold_angles!r} (expected tuple or list)"
            )
        else:
            for idx, ang in enumerate(fold_angles):
                _check_finite(f"nose.fold_angles_deg[{idx}]", ang)

    _check_finite("keel.keel_depth_ratio", getattr(keel, "keel_depth_ratio", None))
    _check_finite("keel.lock_fold_angle_deg", getattr(keel, "lock_fold_angle_deg", None))
    _check_finite("keel.keel_layers", getattr(keel, "keel_layers", None))
    _check_finite("keel.crease_offset_u", getattr(keel, "crease_offset_u", None))

    _check_finite("wing.wingspan_ratio", getattr(wing, "wingspan_ratio", None))
    dih = _check_finite("wing.dihedral_deg", getattr(wing, "dihedral_deg", None))
    _check_finite("wing.elevon_left_deg", getattr(wing, "elevon_left_deg", None))
    _check_finite("wing.elevon_right_deg", getattr(wing, "elevon_right_deg", None))
    _check_finite("wing.winglet_angle_deg", getattr(wing, "winglet_angle_deg", None))

    gsm = _check_finite("paper_gsm", getattr(config, "paper_gsm", None))
    _check_finite("grain_angle_deg", getattr(config, "grain_angle_deg", None))

    if fc is not None:
        if fc != int(fc) or fc < 3.0 or fc > 6.0:
            range_reasons.append(f"nose.fold_count {nose.fold_count!r} outside valid integer range [3, 6]")
    paper_mode = getattr(config, "paper_mode", PAPER_MODE_CLIP_BALLAST)
    if paper_mode not in VALID_PAPER_MODES:
        range_reasons.append(f"Invalid paper_mode {paper_mode!r}; expected one of {VALID_PAPER_MODES}")

    if ballast is not None:
        if paper_mode == PAPER_MODE_PURE_A4_80GSM:
            if ballast != 0.0:
                range_reasons.append(
                    f"pure_a4_80gsm mode forbids external nose ballast: nose_ballast_g={ballast:.4f} != 0.0"
                )
        elif ballast < 0.0 or ballast > 1.5:
            range_reasons.append(f"nose.nose_ballast_g {ballast:.4f} outside valid range [0.0, 1.5]")
    if dih is not None:
        if dih < -5.0 or dih > 15.0:
            range_reasons.append(f"wing.dihedral_deg {dih:.4f} outside valid range [-5.0, 15.0]")
    if gsm is not None:
        if paper_mode == PAPER_MODE_PURE_A4_80GSM:
            if gsm < PURE_A4_MIN_GSM or gsm > PURE_A4_MAX_GSM:
                range_reasons.append(
                    f"pure_a4_80gsm mode requires paper_gsm in [{PURE_A4_MIN_GSM:.1f}, {PURE_A4_MAX_GSM:.1f}], got {gsm:.4f}"
                )
        elif gsm < MIN_PAPER_GSM or gsm > MAX_PAPER_GSM:
            range_reasons.append(
                f"paper_gsm {gsm:.4f} outside valid range [{MIN_PAPER_GSM:.1f}, {MAX_PAPER_GSM:.1f}]"
            )

    return nonfinite_reasons, range_reasons


def validate_tier0(
    candidate: AircraftCandidate,
    thresholds: Optional[GripThresholds] = None,
) -> Tuple[bool, List[str]]:
    """Validate aircraft candidate against strict Tier 0 geometric & physics filter."""
    reasons: List[str] = []
    nonfinite_reasons, range_reasons = _validate_config_params(candidate.config)
    reasons.extend(nonfinite_reasons)
    reasons.extend(range_reasons)
    if nonfinite_reasons:
        return False, reasons
    if candidate.step_count < MIN_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} is below minimum requirement {MIN_FOLD_STEPS}"
        )
    if candidate.step_count > MAX_FOLD_STEPS:
        reasons.append(
            f"Step count {candidate.step_count} exceeds maximum allowable {MAX_FOLD_STEPS}"
        )

    geom = candidate.geometry
    if geom is None:
        reasons.append("Airframe geometry has not been generated")
        return False, reasons

    if not geom.fold_valid:
        reasons.append("Folded solid marked invalid")

    active_thresh = thresholds or GripThresholds(
        min_grip_height_m=0.008,
        min_grip_length_m=0.030,
        min_grip_layers=2,
        max_penetrations=0,
    )

    def _invalid_nonneg(value: Any) -> bool:
        if value is None or isinstance(value, bool):
            return True
        try:
            f = float(value)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(f) or f < 0.0:
            return True
        return False

    if _invalid_nonneg(geom.keel_height_m):
        reasons.append(
            f"Invalid keel height value: {geom.keel_height_m!r}"
        )
    if _invalid_nonneg(geom.keel_length_m):
        reasons.append(
            f"Invalid keel length value: {geom.keel_length_m!r}"
        )
    if _invalid_nonneg(geom.keel_layers):
        reasons.append(
            f"Invalid keel layers value: {geom.keel_layers!r}"
        )

    if not _invalid_nonneg(geom.keel_height_m) and geom.keel_height_m < active_thresh.min_grip_height_m:
        reasons.append(
            f"Keel height {geom.keel_height_m * 1000.0:.1f}mm < required {active_thresh.min_grip_height_m * 1000.0:.1f}mm"
        )
    if not _invalid_nonneg(geom.keel_length_m) and geom.keel_length_m < active_thresh.min_grip_length_m:
        reasons.append(
            f"Keel length {geom.keel_length_m * 1000.0:.1f}mm < required {active_thresh.min_grip_length_m * 1000.0:.1f}mm"
        )
    if not _invalid_nonneg(geom.keel_layers) and geom.keel_layers < active_thresh.min_grip_layers:
        reasons.append(
            f"Keel layers {geom.keel_layers} < required {active_thresh.min_grip_layers}"
        )
    pen_raw = getattr(geom, "penetrations", None)
    pen_count: Optional[int] = None
    pen_invalid = False
    if pen_raw is None or isinstance(pen_raw, bool):
        pen_invalid = True
    else:
        try:
            pen_f = float(pen_raw)
        except (TypeError, ValueError):
            pen_invalid = True
            pen_f = None
        if pen_f is not None:
            if not math.isfinite(pen_f) or pen_f < 0.0 or pen_f != int(pen_f):
                pen_invalid = True
            else:
                pen_count = int(pen_f)
    if pen_invalid:
        reasons.append(
            f"Invalid penetrations value: {pen_raw!r}"
        )
    elif pen_count is not None and pen_count > active_thresh.max_penetrations:
        reasons.append(
            f"Self-intersection detected: {pen_count} penetration(s) > max allowed {active_thresh.max_penetrations}"
        )
    if not bool(getattr(geom, "thickness_limit_ok", True)):
        reasons.append("Paper thickness bend-radius limit (Gallivan bound) exceeded")
    if not bool(getattr(geom, "flat_foldable_ok", True)):
        reasons.append("Flat-foldability theorem violation (Kawasaki/Maekawa)")
    el_strain = float(candidate.metadata.get("max_elevon_edge_strain", 0.0))
    if math.isfinite(el_strain) and el_strain > 0.05:
        reasons.append(
            f"Continuous elevon non-isometric edge strain {el_strain * 100.0:.2f}% exceeds 5.0% paper tear limit"
        )

    try:
        dims = {
            "mass_kg": geom.mass_kg,
            "wing_area_m2": geom.wing_area_m2,
            "planform_area_m2": geom.planform_area_m2,
            "wingspan_m": geom.wingspan_m,
            "chord_m": geom.chord_m,
        }
        dims_ok = True
        for name, val in dims.items():
            if val is None or isinstance(val, bool):
                dims_ok = False
                reasons.append(f"Invalid {name} value: {val!r}")
                continue
            try:
                fv = float(val)
            except (TypeError, ValueError):
                dims_ok = False
                reasons.append(f"Invalid {name} value: {val!r}")
                continue
            if not math.isfinite(fv):
                dims_ok = False
                reasons.append(f"Non-finite {name} value: {val!r}")
        if dims_ok:
            if not (float(dims["mass_kg"]) > 0.0):
                reasons.append("Degenerate mass_kg (must be > 0)")
            if not (float(dims["wing_area_m2"]) > 0.0):
                reasons.append("Degenerate wing_area_m2 (must be > 0)")
            if not (float(dims["wingspan_m"]) > 0.0):
                reasons.append("Degenerate wingspan_m (must be > 0)")
            elif float(dims["wingspan_m"]) > 0.211:
                reasons.append(
                    f"Uncut A4 span violation: wingspan {float(dims['wingspan_m']) * 1000.0:.1f} mm exceeds 210 mm sheet width"
                )
            if not (float(dims["chord_m"]) > 0.0):
                reasons.append("Degenerate chord_m (must be > 0)")
            if not (float(dims["planform_area_m2"]) > 1.0e-5):
                reasons.append("Degenerate planform_area_m2 (must be > 1.0e-5)")
    except (TypeError, ValueError, AttributeError):
        reasons.append("Non-finite or degenerate physical geometry dimensions")

    # 4. Mesh penetration check (self-intersection)
    # Use the penetration count from the grip report or detect_penetrations if available
    if candidate.raw_genome is not None:
        try:
            genome = candidate.raw_genome
            if hasattr(genome, "faces") and genome.faces is not None:
                if isinstance(getattr(getattr(genome, "pattern", None), "faces", None), (list, tuple)):
                    adj = adjacent_panel_pairs(genome.pattern)
                    sep = separated_polygons(genome)
                    hits = detect_penetrations(genome.faces, adjacency=adj, polygons=sep)
                else:
                    hits = detect_penetrations(genome.faces)
                if len(hits) > 0:
                    reasons.append(
                        f"Mesh self-penetration detected: {len(hits)} face pairs intersect"
                    )
            else:
                cached_fold = getattr(candidate, "_folded_cache", None)
                if (
                    isinstance(cached_fold, tuple)
                    and len(cached_fold) == 2
                    and cached_fold[0] == candidate.config
                ):
                    geometry_obj = cached_fold[1]
                else:
                    geometry_obj = fold_genome(genome, paper_gsm=getattr(candidate.config, "paper_gsm", 100.0))
                    setattr(candidate, "_folded_cache", (candidate.config, geometry_obj))
                cached_rep = getattr(geometry_obj, "_default_grip_report_cache", None)
                if cached_rep is not None:
                    report = cached_rep
                else:
                    cached_hits = getattr(geometry_obj, "_strict_penetrations_cache", None)
                    report = evaluate_grip(geometry_obj, penetrations=cached_hits)
                    setattr(geometry_obj, "_default_grip_report_cache", report)
                p_raw = getattr(report, "penetrations", None)
                p_invalid = False
                p_count: Optional[int] = None
                if p_raw is None or isinstance(p_raw, bool):
                    p_invalid = True
                else:
                    try:
                        p_f = float(p_raw)
                    except (TypeError, ValueError):
                        p_invalid = True
                        p_f = None
                    if p_f is not None:
                        if not math.isfinite(p_f) or p_f < 0.0 or p_f != int(p_f):
                            p_invalid = True
                        else:
                            p_count = int(p_f)
                if p_invalid:
                    reasons.append(
                        f"Invalid penetrations from grip report: {p_raw!r}"
                    )
                elif p_count is not None and p_count > 0:
                    reasons.append(
                        f"Mesh self-penetration detected: {p_count} face pairs intersect"
                    )
                if report.grip_length_m > 0.0 and all(math.isfinite(float(v)) for v in geom.cg_m):
                    cg_x = float(geom.cg_m[0])
                    gx_min, gx_max = float(report.grip_x_range_m[0]), float(report.grip_x_range_m[1])
                    if cg_x < gx_min - 0.015 or cg_x > gx_max + 0.015:
                        reasons.append(
                            f"Post-ballast CG x={cg_x:.4f} m lies outside contiguous grip keel [{gx_min:.4f}, {gx_max:.4f}] m (cg-outside-grip)"
                        )
        except Exception:
            reasons.append("Penetration re-validation failed during mesh evaluation")

    # Post-ballast CG must remain physically inside the A4 3D envelope on all 3 axes (+/-0.15 m)
    if (
        not all(math.isfinite(float(v)) for v in geom.cg_m)
        or abs(float(geom.cg_m[0])) > 0.15
        or abs(float(geom.cg_m[1])) > 0.15
        or abs(float(geom.cg_m[2])) > 0.15
    ):
        reasons.append(
            f"CG ({geom.cg_m[0]:.4f}, {geom.cg_m[1]:.4f}, {geom.cg_m[2]:.4f}) m is non-finite or outside physical A4 envelope"
        )

    return (len(reasons) == 0), reasons


class OrigamiAdapter:
    """Bridges parametric configs to OrigamiGenome and strictly audited folded geometry."""

    def __init__(self, compiler: Optional[ParametricOrigamiCompiler] = None) -> None:
        self.compiler = compiler or ParametricOrigamiCompiler()

    def compile_candidate(
        self,
        config: ParametricOrigamiConfig,
        candidate_id: Optional[str] = None,
        raise_on_failure: bool = False,
        include_macro: bool = True,
        **kwargs: Any,
    ) -> AircraftCandidate:
        """Compile a parametric config into a strictly validated AircraftCandidate."""
        cid = candidate_id or f"v3-cand-{uuid.uuid4().hex[:8]}"
        nonfinite_reasons, range_reasons = _validate_config_params(config)
        if nonfinite_reasons:
            all_reasons = nonfinite_reasons + range_reasons
            if raise_on_failure:
                raise ValueError(f"Invalid config for {cid}: {'; '.join(all_reasons)}")
            cand_bad = AircraftCandidate(
                candidate_id=cid,
                config=config,
                step_count=0,
                raw_genome=None,
                geometry=None,
            )
            cand_bad.metadata["fold_failed"] = True
            cand_bad.metadata["fold_error"] = "; ".join(nonfinite_reasons)
            cand_bad.metadata["tier0_valid"] = False
            cand_bad.metadata["tier0_reasons"] = all_reasons
            return cand_bad

        steps = self.compiler.compile_steps(config)
        step_count = len(steps)
        genome = OrigamiGenome(
            steps=steps,
            key=cid,
            label=f"Parametric 20-step {cid}",
            strategy="v3_parametric",
        )

        raw_nose_fold_count = config.nose.fold_count
        try:
            _fc_f = float(raw_nose_fold_count)
        except (TypeError, ValueError):
            _fc_f = float("nan")
        if math.isfinite(_fc_f):
            clamped_nose_fold_count = int(max(3.0, min(6.0, _fc_f)))
        else:
            clamped_nose_fold_count = 6

        raw_nose_length_ratio = config.nose.nose_length_ratio
        try:
            _nlr_f = float(raw_nose_length_ratio)
        except (TypeError, ValueError):
            _nlr_f = float("nan")
        if math.isfinite(_nlr_f):
            clamped_nose_length_ratio = max(0.22, min(0.55, _nlr_f))
        else:
            clamped_nose_length_ratio = 0.22

        foldability = validate_crease_pattern_physics(
            steps=steps,
            paper_gsm=config.paper_gsm,
            nose_fold_count=clamped_nose_fold_count,
            nose_length_ratio=clamped_nose_length_ratio,
        )

        geometry: Optional[AirframeGeometry] = None
        geometry_obj: Any = None
        fold_failed = False
        fold_error = None

        try:
            geometry_obj = fold_genome(genome, paper_gsm=config.paper_gsm)
            geometry = extract_airframe_geometry(
                geometry_obj,
                step_count=step_count,
                thickness_limit_ok=foldability.thickness_limit_ok,
                flat_foldable_ok=foldability.flat_foldable_ok,
            )
            raw_ballast_g = float(getattr(config.nose, "nose_ballast_g", 0.0))
            ballast_g = raw_ballast_g if (math.isfinite(raw_ballast_g) and 0.0 <= raw_ballast_g <= 1.5) else 0.0
            if ballast_g > 0.0 and geometry is not None:
                m_paper = float(geometry.mass_kg)
                m_b = ballast_g * 1.0e-3
                m_tot = m_paper + m_b
                # Place ballast physically inside the folded A4 nose keel (25 mm aft of physical nose tip)
                phys_nose_x = min(float(geometry.nose_tip_x_m), 0.5 * 0.297)
                x_b = max(float(geometry.cg_m[0]), phys_nose_x - 0.025)
                all_ys = [pt[1] for _f in geometry_obj.faces for pt in getattr(_f, "poly3d", ())]
                y_lo = min(all_ys) if all_ys else -0.02
                y_hi = max(all_ys) if all_ys else 0.0
                y_b_raw = y_lo + 0.5 * max(0.0, min(float(geometry.keel_height_m), 0.04))
                y_b = max(y_lo, min(y_hi, y_b_raw))
                keel_u = max(0.48, min(0.52, float(getattr(config.keel, "crease_offset_u", 0.5))))
                z_b = (keel_u - 0.5) * 0.210
                cgx = (m_paper * geometry.cg_m[0] + m_b * x_b) / m_tot
                cgy = (m_paper * geometry.cg_m[1] + m_b * y_b) / m_tot
                cgz = (m_paper * geometry.cg_m[2] + m_b * z_b) / m_tot
                new_inertia: Optional[Tuple[float, float, float]] = geometry.inertia_kg_m2
                new_products: Optional[Tuple[float, float, float]] = geometry.inertia_products_kg_m2
                if new_inertia is not None:
                    dx_p = geometry.cg_m[0] - cgx
                    dy_p = geometry.cg_m[1] - cgy
                    dz_p = geometry.cg_m[2] - cgz
                    dx_b = x_b - cgx
                    dy_b = y_b - cgy
                    dz_b = z_b - cgz
                    ixx_n = new_inertia[0] + m_paper * (dy_p * dy_p + dz_p * dz_p) + m_b * (dy_b * dy_b + dz_b * dz_b)
                    iyy_n = new_inertia[1] + m_paper * (dx_p * dx_p + dz_p * dz_p) + m_b * (dx_b * dx_b + dz_b * dz_b)
                    izz_n = new_inertia[2] + m_paper * (dx_p * dx_p + dy_p * dy_p) + m_b * (dx_b * dx_b + dy_b * dy_b)
                    new_inertia = (max(ixx_n, 1.0e-7), max(iyy_n, 1.0e-7), max(izz_n, 1.0e-7))
                    p_ixy, p_ixz, p_iyz = new_products if new_products is not None else (0.0, 0.0, 0.0)
                    ixy_n = p_ixy - m_paper * dx_p * dy_p - m_b * dx_b * dy_b
                    ixz_n = p_ixz - m_paper * dx_p * dz_p - m_b * dx_b * dz_b
                    iyz_n = p_iyz - m_paper * dy_p * dz_p - m_b * dy_b * dz_b
                    new_products = (float(ixy_n), float(ixz_n), float(iyz_n))
                geometry = AirframeGeometry(
                    mass_kg=m_tot, wing_area_m2=geometry.wing_area_m2, wingspan_m=geometry.wingspan_m,
                    chord_m=geometry.chord_m, aspect_ratio=geometry.aspect_ratio, cg_m=(cgx, cgy, cgz),
                    keel_height_m=geometry.keel_height_m, keel_length_m=geometry.keel_length_m,
                    keel_layers=geometry.keel_layers, step_count=geometry.step_count,
                    planform_area_m2=geometry.planform_area_m2, planform_aspect_ratio=geometry.planform_aspect_ratio,
                    penetrations=geometry.penetrations, fold_valid=geometry.fold_valid,
                    thickness_limit_ok=geometry.thickness_limit_ok, flat_foldable_ok=geometry.flat_foldable_ok,
                    nose_tip_x_m=geometry.nose_tip_x_m,
                    inertia_kg_m2=new_inertia,
                    inertia_products_kg_m2=new_products,
                )
        except Exception as e:
            if raise_on_failure:
                raise RuntimeError(f"Fold evaluation failed for {cid}: {e}") from e
            fold_failed = True
            fold_error = str(e)
            geometry = None

        candidate = AircraftCandidate(
            candidate_id=cid,
            config=config,
            step_count=step_count,
            raw_genome=genome,
            geometry=geometry,
        )
        if geometry_obj is not None:
            setattr(candidate, "_folded_cache", (config, geometry_obj))
            pat_obj = getattr(geometry_obj, "pattern", None)
            if pat_obj is not None:
                candidate.metadata["max_elevon_edge_strain"] = float(
                    getattr(pat_obj, "max_elevon_edge_strain", 0.0)
                )
            cg_layers = int(getattr(geometry_obj, "_grip_cg_layers", 0))
            if cg_layers > 0:
                candidate.metadata["grip_cg_layers"] = cg_layers
        candidate.metadata["foldability_reasons"] = list(foldability.reasons)
        candidate.metadata["paper_mode"] = str(getattr(config, "paper_mode", PAPER_MODE_CLIP_BALLAST))
        ballast_val = float(getattr(config.nose, "nose_ballast_g", 0.0) or 0.0)
        if math.isfinite(ballast_val) and ballast_val > 0.0:
            candidate.metadata["delta_cd0_clip"] = round(0.0012 * ballast_val, 6)
        if fold_failed:
            candidate.metadata["fold_failed"] = True
            candidate.metadata["fold_error"] = fold_error

        valid, reasons = validate_tier0(candidate)
        if fold_failed:
            valid = False
            reasons.append(f"Fold engine failed for {cid}: {fold_error}")
        candidate.metadata["tier0_valid"] = valid
        candidate.metadata["tier0_reasons"] = reasons

        if include_macro:
            try:
                from .kernel_25d import compile_macro_origami
                macro_steps, _ = compile_macro_origami(config)
                candidate.metadata["macro_step_count"] = len(macro_steps)
                candidate.metadata["macro_steps"] = [
                    {
                        "step_index": s.step_index,
                        "name": s.name,
                        "fold_type": s.fold_type,
                        "angle_deg": s.angle_deg,
                        "mountain": s.mountain,
                        "desc": s.desc,
                    }
                    for s in macro_steps
                ]
            except Exception:
                pass

        return candidate

    def validate_tier0(
        self,
        candidate: AircraftCandidate,
        thresholds: Optional[GripThresholds] = None,
    ) -> Tuple[bool, List[str]]:
        """Validate candidate against Tier 0 filters."""
        return validate_tier0(candidate, thresholds=thresholds)
