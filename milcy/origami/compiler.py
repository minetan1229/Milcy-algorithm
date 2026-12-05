"""Parametric origami sequence compiler with physical foldability checks.

Compiles a 3-phase high-level specification into a concrete FoldStep sequence (9 to 15 steps for fold_count in [3, 5]; MIN_FOLD_STEPS=6):
  Phase 1: Nose multi-layer folds (3-6 folds, taper, tip rigidity, forward CG)
  Phase 2: Keel depth & lock folds (structural grip >= 8mm, >= 2 layers)
  Phase 3: Wings, dihedral, elevons (signed), and winglets

Enforces computational origami physics:
  - Gallivan paper-thickness bend-limit constraint for multi-layer nose/keel folds
  - Kawasaki's theorem (alternating sector angle sum == 180 deg) for flat-fold vertices
  - Maekawa's theorem (|M - V| == 2) for flat-fold interior vertices

Navigation Guide:
  - Entry point: ParametricOrigamiCompiler.compile_steps() / compile_macro_steps()
  - Layout & material helpers: compute_origami_layout_params(), paper_thickness_m(), gallivan_min_fold_length_m()
  - Foldability checks: check_vertex_kawasaki_maekawa(), validate_crease_pattern_physics()
  - Called by: milcy/origami/adapter.py, milcy/origami/kernel_25d.py, milcy/aero/benchmark.py, milcy/cfd/stl_export.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from milcy.interfaces import (
    MAX_FOLD_STEPS,
    ParametricOrigamiConfig,
)
from milcy.origami.domain import (
    MIN_PAPER_GSM,
    RESIDUAL_CREASE_DEG,
    SHEET_LENGTH_M,
    SHEET_WIDTH_M,
    Crease,
)
from milcy.origami.layout import OrigamiLayoutParams as OrigamiLayoutParams, compute_origami_layout_params as compute_origami_layout_params
from milcy.origami.genome import (
    FoldStep,
    genome_from_creases,
)

PAPER_BULK_DENSITY_KGM3: float = 800.0


def _clip_uv_point(pt: Tuple[float, float]) -> Tuple[float, float]:
    return (max(0.0, min(1.0, float(pt[0]))), max(0.0, min(1.0, float(pt[1]))))


def _clip_uv_segment(
    p0: Tuple[float, float], p1: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Clip a 2D UV segment against [0, 1]^2 using Liang-Barsky to preserve exact azimuth."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p_val, q_val in ((-dx, x0), (dx, 1.0 - x0), (-dy, y0), (dy, 1.0 - y0)):
        if abs(p_val) < 1.0e-12:
            if q_val < 0.0:
                return _clip_uv_point(p0), _clip_uv_point(p1)
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return _clip_uv_point(p0), _clip_uv_point(p1)
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return _clip_uv_point(p0), _clip_uv_point(p1)
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def _clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))


def paper_thickness_m(paper_gsm: float) -> float:
    """Compute physical sheet thickness t = (gsm * 1e-3) / rho in metres."""
    gsm = float(paper_gsm)
    safe_gsm = max(gsm, MIN_PAPER_GSM) if math.isfinite(gsm) else MIN_PAPER_GSM
    return (safe_gsm * 1.0e-3) / PAPER_BULK_DENSITY_KGM3


def folded_nose_thickness_m(
    paper_gsm: float,
    fold_count: int,
    min_thickness_m: float = 0.0008,
    max_thickness_m: float = 0.0080,
    springback_factor: float = 1.8,
) -> float:
    """Estimate physical folded nose/keel stack thickness [m] including paper springback."""
    n_folds = max(1, min(6, int(fold_count)))
    t_sheet = paper_thickness_m(float(paper_gsm))
    t_stack = float(springback_factor) * t_sheet * float(1 << n_folds)
    return max(float(min_thickness_m), min(float(max_thickness_m), t_stack))


def gallivan_min_fold_length_m(thickness_m: float, fold_count: int) -> float:
    """Gallivan's single-direction paper-folding length lower bound."""
    n = max(0, int(fold_count))
    if n == 0:
        return 0.0
    two_n = float(1 << min(n, 20))
    return (math.pi * max(thickness_m, 1.0e-6) / 6.0) * (two_n + 4.0) * (two_n - 1.0)


@dataclass(frozen=True)
class FoldabilityAuditResult:
    """Result of Kawasaki, Maekawa, and finite-thickness foldability validation."""

    flat_foldable_ok: bool
    thickness_limit_ok: bool
    kawasaki_max_error_deg: float
    maekawa_violations: int
    required_length_m: float
    available_length_m: float
    reasons: Tuple[str, ...] = ()


def check_vertex_kawasaki_maekawa(
    sector_angles_deg: Sequence[float],
    fold_senses: Sequence[int],
    angle_tol_deg: float = 1.5,
) -> Tuple[bool, bool, float]:
    """Verify Kawasaki's and Maekawa's theorems at a single interior flat-fold vertex."""
    n = len(sector_angles_deg)
    if n < 4 or n % 2 != 0 or len(fold_senses) != n:
        return False, False, 180.0
    total_angle = sum(float(a) for a in sector_angles_deg)
    if abs(total_angle - 360.0) > angle_tol_deg * 2.0:
        return False, False, abs(total_angle - 360.0)
    even_sum = sum(float(sector_angles_deg[i]) for i in range(0, n, 2))
    odd_sum = sum(float(sector_angles_deg[i]) for i in range(1, n, 2))
    kawasaki_err = max(abs(even_sum - 180.0), abs(odd_sum - 180.0))
    kawasaki_ok = kawasaki_err <= angle_tol_deg
    mv_diff = abs(sum(1 if s > 0 else -1 for s in fold_senses))
    maekawa_ok = mv_diff == 2
    return kawasaki_ok, maekawa_ok, kawasaki_err


def _segment_intersection_2d(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    q0: Tuple[float, float],
    q1: Tuple[float, float],
    eps: float = 1.0e-9,
) -> Tuple[bool, Tuple[float, float]]:
    """Return (intersects_strictly_inside, (x, y)) for two 2D crease segments."""
    rx, ry = p1[0] - p0[0], p1[1] - p0[1]
    sx, sy = q1[0] - q0[0], q1[1] - q0[1]
    denom = rx * sy - ry * sx
    if abs(denom) <= eps:
        return False, (0.0, 0.0)
    dx, dy = q0[0] - p0[0], q0[1] - p0[1]
    t = (dx * sy - dy * sx) / denom
    u = (dx * ry - dy * rx) / denom
    margin = 1.0e-5
    if -margin <= t <= 1.0 + margin and -margin <= u <= 1.0 + margin:
        return True, (p0[0] + t * rx, p0[1] + t * ry)
    return False, (0.0, 0.0)


def validate_crease_pattern_physics(
    steps: Sequence[FoldStep],
    paper_gsm: float = 100.0,
    nose_fold_count: int = 4,
    nose_length_ratio: float = 0.28,
) -> FoldabilityAuditResult:
    """Audit a fold sequence for Gallivan thickness limits and flat-foldability."""
    reasons: List[str] = []
    thickness = paper_thickness_m(paper_gsm)
    n_seq_folds = max(0, int(nose_fold_count))
    required_len = gallivan_min_fold_length_m(thickness, n_seq_folds)
    available_len = max(1.0e-4, float(nose_length_ratio) * SHEET_LENGTH_M)
    thickness_ok = required_len <= available_len
    if not thickness_ok:
        reasons.append(
            f"Paper thickness bend limit exceeded: {nose_fold_count} folds at "
            f"{paper_gsm:.0f}gsm require {required_len * 1000.0:.1f}mm > "
            f"available nose length {available_len * 1000.0:.1f}mm"
        )

    flat_steps = [s for s in steps if abs(s.fold_angle_deg) >= 120.0]
    raw_uv_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = []
    finite_uv_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = []
    for s in flat_steps:
        p0 = (s.crease_line[0][0] * SHEET_WIDTH_M, s.crease_line[0][1] * SHEET_LENGTH_M)
        p1 = (s.crease_line[1][0] * SHEET_WIDTH_M, s.crease_line[1][1] * SHEET_LENGTH_M)
        seg = (p0, p1, 1 if s.mountain else -1)
        raw_uv_segments.append(seg)
        if not s.group and s.set_group_pair is None:
            finite_uv_segments.append(seg)
    uv_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = list(raw_uv_segments)

    # Replay sequential flat folds in 2.5D kernel to recover reflected UV crease lines on multi-ply layers.
    # Restrict each step to polygons overlapping the finite crease segment so unilateral folds
    # (e.g. left-only corner/collar folds) do not cut unrelated opposite-side layers.
    try:
        from milcy.origami.kernel_25d import FoldedPolygon2D, Sequential2DOrigamiKernel, _matmul3, _matvec3, identity3, make_reflection_matrix

        kernel = Sequential2DOrigamiKernel()
        id3 = identity3()
        for s in flat_steps:
            u0, v0 = float(s.crease_line[0][0]), float(s.crease_line[0][1])
            u1, v1 = float(s.crease_line[1][0]), float(s.crease_line[1][1])
            du, dv = u1 - u0, v1 - v0
            seg_len_uv = math.hypot(du, dv)
            if seg_len_uv < 1.0e-9:
                continue
            step_sense = 1 if s.mountain else -1
            seg_u_lo, seg_u_hi = min(u0, u1) - 1.0e-4, max(u0, u1) + 1.0e-4
            seg_v_lo, seg_v_hi = min(v0, v1) - 1.0e-4, max(v0, v1) + 1.0e-4
            # Check all reflected layers (including even-bounce face_up=True layers) whose cut overlaps this segment
            for poly in list(kernel.polygons):
                if poly.uv_affine_inv == id3:
                    continue
                _, _, cut_seg = kernel.clip_polygon(poly, (u0, v0), (du, dv))
                if cut_seg is None:
                    continue
                cu0, cv0 = cut_seg[0]
                cu1, cv1 = cut_seg[1]
                if max(cu0, cu1) < seg_u_lo or min(cu0, cu1) > seg_u_hi or max(cv0, cv1) < seg_v_lo or min(cv0, cv1) > seg_v_hi:
                    continue
                # Clip cut_seg onto [0, 1] parameter interval of the finite crease segment
                t0 = ((cu0 - u0) * du + (cv0 - v0) * dv) / (seg_len_uv * seg_len_uv)
                t1 = ((cu1 - u0) * du + (cv1 - v0) * dv) / (seg_len_uv * seg_len_uv)
                ta, tb = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
                if tb - ta <= 1.0e-3:
                    continue
                p_a = (u0 + ta * du, v0 + ta * dv)
                p_b = (u0 + tb * du, v0 + tb * dv)
                uv0 = poly.to_uv(p_a)
                uv1 = poly.to_uv(p_b)
                mp0 = (uv0[0] * SHEET_WIDTH_M, uv0[1] * SHEET_LENGTH_M)
                mp1 = (uv1[0] * SHEET_WIDTH_M, uv1[1] * SHEET_LENGTH_M)
                if math.hypot(mp1[0] - mp0[0], mp1[1] - mp0[1]) <= 1.0e-5:
                    continue
                # On a flipped layer (face_up=False), mountain/valley sense reverses in flat UV space
                eff_sense = step_sense if poly.face_up else -step_sense
                raw_p0 = (u0 * SHEET_WIDTH_M, v0 * SHEET_LENGTH_M)
                raw_p1 = (u1 * SHEET_WIDTH_M, v1 * SHEET_LENGTH_M)
                if (
                    min(math.hypot(mp0[0] - raw_p0[0], mp0[1] - raw_p0[1]), math.hypot(mp0[0] - raw_p1[0], mp0[1] - raw_p1[1])) > 2.0e-3
                    or min(math.hypot(mp1[0] - raw_p0[0], mp1[1] - raw_p0[1]), math.hypot(mp1[0] - raw_p1[0], mp1[1] - raw_p1[1])) > 2.0e-3
                ):
                    uv_segments.append((mp0, mp1, eff_sense))
            # Verify reflected-group targets geometrically (no blanket set_group bypass):
            # Only the 6 canonical compiler-emitted nose-pocket direction stubs are exempted when
            # a matching reflected polygon exists; every other reflected-group step (including
            # default set_group="base" or arbitrary set_group="bogus_slit") must span boundary-to-
            # boundary across a matching reflected polygon in working-plane or pre-image UV space.
            _COMPILER_NOSE_STUBS = {
                ("nose_lock_l", "nose_tip_l"),
                ("nose_lock_r", "nose_tip_r"),
                ("nose_reinforce_l", "nose_rf_l"),
                ("nose_reinforce_r", "nose_rf_r"),
                ("nose_tuck_l", "nose_tuck_l"),
                ("nose_tuck_r", "nose_tuck_r"),
            }
            is_compiler_nose_stub = (str(s.label), str(s.set_group)) in _COMPILER_NOSE_STUBS
            valid_reflected_target = False
            if bool(s.group) and s.set_group_pair is None:
                for poly in kernel.polygons:
                    if poly.uv_affine_inv == id3 or poly.group not in s.group:
                        continue
                    if is_compiler_nose_stub:
                        valid_reflected_target = True
                        break
                    uv_verts = [poly.to_uv(vx_vy) for vx_vy in poly.vertices]
                    uv_poly = FoldedPolygon2D(
                        fid=poly.fid,
                        vertices=uv_verts,
                        z_index=poly.z_index,
                        face_up=poly.face_up,
                        uv_affine_inv=id3,
                        group=poly.group,
                    )
                    for cpoly in (poly, uv_poly):
                        _, _, cut_seg = kernel.clip_polygon(cpoly, (u0, v0), (du, dv))
                        if cut_seg is None:
                            continue
                        cu0, cv0 = cut_seg[0]
                        cu1, cv1 = cut_seg[1]
                        t0 = ((cu0 - u0) * du + (cv0 - v0) * dv) / (seg_len_uv * seg_len_uv)
                        t1 = ((cu1 - u0) * du + (cv1 - v0) * dv) / (seg_len_uv * seg_len_uv)
                        t_lo, t_hi = min(t0, t1), max(t0, t1)
                        cut_len_m = math.hypot((cu1 - cu0) * SHEET_WIDTH_M, (cv1 - cv0) * SHEET_LENGTH_M)
                        if cut_len_m <= 1.0e-5:
                            continue
                        if 0.0 <= t_lo + 1.0e-2 and 1.0 >= t_hi - 1.0e-2:
                            valid_reflected_target = True
                            break
                    if valid_reflected_target:
                        break
            if s.set_group_pair is None and s.group and not valid_reflected_target:
                finite_uv_segments.append((
                    (u0 * SHEET_WIDTH_M, v0 * SHEET_LENGTH_M),
                    (u1 * SHEET_WIDTH_M, v1 * SHEET_LENGTH_M),
                    step_sense,
                ))
            # Advance 2.5D kernel: symmetric crease-and-open folds (set_group_pair) split in place
            # so subsequent left/right bilateral nose folds do not miss the left half.
            if s.set_group_pair is not None:
                split_polys: List[FoldedPolygon2D] = []
                for poly in kernel.polygons:
                    stay_v, move_v, _ = kernel.clip_polygon(poly, (u0, v0), (du, dv))
                    if move_v is not None:
                        split_polys.append(FoldedPolygon2D(kernel.next_fid, move_v, poly.z_index, poly.face_up, poly.uv_affine_inv, s.set_group_pair[0]))
                        kernel.next_fid += 1
                    if stay_v is not None:
                        split_polys.append(FoldedPolygon2D(kernel.next_fid, stay_v, poly.z_index, poly.face_up, poly.uv_affine_inv, s.set_group_pair[1]))
                        kernel.next_fid += 1
                if split_polys:
                    kernel.polygons = split_polys
            elif seg_u_lo <= 0.05 and seg_u_hi >= 0.95 or (abs(u0 - u1) < 1e-4 and seg_v_lo <= 0.05 and seg_v_hi >= 0.95):
                kernel.execute_fold((u0, v0), (du, dv), mountain=bool(s.mountain))
            else:
                refl = make_reflection_matrix((u0, v0), (du, dv), kernel.sheet_width_m, kernel.sheet_length_m)
                max_z = max((p.z_index for p in kernel.polygons), default=0)
                min_z = min((p.z_index for p in kernel.polygons), default=0)
                next_polys: List[FoldedPolygon2D] = []
                moved_local = []
                for poly in kernel.polygons:
                    stay_v, move_v, cut_seg = kernel.clip_polygon(poly, (u0, v0), (du, dv))
                    if cut_seg is None:
                        next_polys.append(poly)
                        continue
                    cu0, cv0 = cut_seg[0]
                    cu1, cv1 = cut_seg[1]
                    if max(cu0, cu1) < seg_u_lo or min(cu0, cu1) > seg_u_hi or max(cv0, cv1) < seg_v_lo or min(cv0, cv1) > seg_v_hi:
                        next_polys.append(poly)
                        continue
                    if stay_v is not None:
                        next_polys.append(
                            FoldedPolygon2D(
                                fid=kernel.next_fid,
                                vertices=stay_v,
                                z_index=poly.z_index,
                                face_up=poly.face_up,
                                uv_affine_inv=poly.uv_affine_inv,
                                group=poly.group,
                            )
                        )
                        kernel.next_fid += 1
                    if move_v is not None:
                        refl_v = [_matvec3(refl, (vx, vy, 1.0))[:2] for vx, vy in move_v]
                        refl_v.reverse()
                        moved_local.append((poly.z_index, refl_v, not poly.face_up, _matmul3(poly.uv_affine_inv, refl), s.set_group or poly.group))
                moved_local.sort(key=lambda item: item[0] if bool(s.mountain) else -item[0])
                for rank, (_, verts, f_up, aff, grp) in enumerate(moved_local):
                    nz = (min_z - 1 - rank) if bool(s.mountain) else (max_z + 1 + rank)
                    next_polys.append(
                        FoldedPolygon2D(
                            fid=kernel.next_fid,
                            vertices=verts,
                            z_index=nz,
                            face_up=f_up,
                            uv_affine_inv=aff,
                            group=grp,
                        )
                    )
                    kernel.next_fid += 1
                kernel.polygons = next_polys
    except Exception as exc:
        reasons.append(f"2.5D crease replay failed (fail-closed): {exc}")
        return FoldabilityAuditResult(
            flat_foldable_ok=False,
            thickness_limit_ok=thickness_ok,
            kawasaki_max_error_deg=180.0,
            maekawa_violations=1,
            required_length_m=required_len,
            available_length_m=available_len,
            reasons=tuple(reasons),
        )

    vertex_merge_tol_m = 5.0e-4

    def _collect_vertex_clusters(
        segs: Sequence[Tuple[Tuple[float, float], Tuple[float, float], int]],
    ) -> List[Tuple[Tuple[float, float], List[Tuple[float, int]]]]:
        clusters: List[Tuple[Tuple[float, float], List[Tuple[float, int]]]] = []
        for i in range(len(segs)):
            p0, p1, sense_i = segs[i]
            for j in range(i + 1, len(segs)):
                q0, q1, sense_j = segs[j]
                hit, pt = _segment_intersection_2d(p0, p1, q0, q1)
                if not hit:
                    continue
                bmargin = 1.0e-4
                if not (bmargin < pt[0] < SHEET_WIDTH_M - bmargin and bmargin < pt[1] < SHEET_LENGTH_M - bmargin):
                    continue
                best_idx = -1
                best_dist = vertex_merge_tol_m
                for idx, (anchor, _) in enumerate(clusters):
                    dist = math.hypot(pt[0] - anchor[0], pt[1] - anchor[1])
                    if dist <= best_dist:
                        best_dist = dist
                        best_idx = idx
                if best_idx >= 0:
                    rays = clusters[best_idx][1]
                else:
                    rays = []
                    clusters.append((pt, rays))
                seg_len_i = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                seg_len_j = math.hypot(q1[0] - q0[0], q1[1] - q0[1])
                for end_pt, sense, seg_len in (
                    (p0, sense_i, seg_len_i),
                    (p1, sense_i, seg_len_i),
                    (q0, sense_j, seg_len_j),
                    (q1, sense_j, seg_len_j),
                ):
                    if math.hypot(end_pt[0] - pt[0], end_pt[1] - pt[1]) <= 1.0e-5 * max(seg_len, 1.0):
                        continue
                    ang = math.degrees(math.atan2(end_pt[1] - pt[1], end_pt[0] - pt[0])) % 360.0
                    if not any(abs(((ang - a + 180.0) % 360.0) - 180.0) < 0.5 for a, _ in rays):
                        rays.append((ang, sense))
        return clusters

    # Check both static crease pattern and 2.5D-replayed UV crease pattern so neither
    # raw odd-degree T-junctions nor reflected multi-ply violations can slip through.
    vertex_clusters = _collect_vertex_clusters(raw_uv_segments)
    # Unconditionally catch isolated slits and degree-1 interior dead-end endpoints
    bmargin = 1.0e-4
    def _is_in(pt: Tuple[float, float]) -> bool:
        return bmargin < pt[0] < SHEET_WIDTH_M - bmargin and bmargin < pt[1] < SHEET_LENGTH_M - bmargin

    # Include non-flat rigid folds (1 deg < |angle| < 120 deg, excluding smooth continuous elevons)
    # in isolated dead-end slit checking so shallow-angle interior slits cannot bypass the 120 deg gate.
    nonflat_rigid_segs: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = []
    for s in steps:
        if 1.0 < abs(s.fold_angle_deg) < 120.0 and not str(s.label).startswith("elevon") and s.set_group not in ("winglet_l", "winglet_r", "elevon_l", "elevon_r"):
            p0 = (s.crease_line[0][0] * SHEET_WIDTH_M, s.crease_line[0][1] * SHEET_LENGTH_M)
            p1 = (s.crease_line[1][0] * SHEET_WIDTH_M, s.crease_line[1][1] * SHEET_LENGTH_M)
            nonflat_rigid_segs.append((p0, p1, 1 if s.mountain else -1))
    all_rigid_segs = list(raw_uv_segments) + nonflat_rigid_segs
    slit_anchors = [anc for anc, _ in _collect_vertex_clusters(all_rigid_segs)] if nonflat_rigid_segs else [anc for anc, _ in vertex_clusters]
    slit_check_segs = list(finite_uv_segments) + nonflat_rigid_segs
    has_boundary_crease = any((not _is_in(p0)) or (not _is_in(p1)) for p0, p1, _ in slit_check_segs)
    base_anchors = slit_anchors
    for p0, p1, sense_i in slit_check_segs:
        p0_hit = any(math.hypot(p0[0] - anc[0], p0[1] - anc[1]) <= vertex_merge_tol_m for anc in base_anchors)
        p1_hit = any(math.hypot(p1[0] - anc[0], p1[1] - anc[1]) <= vertex_merge_tol_m for anc in base_anchors)
        for ep, other, hit in ((p0, p1, p0_hit), (p1, p0, p1_hit)):
            if _is_in(ep) and not hit and (has_boundary_crease or (not p0_hit and not p1_hit)):
                ang = math.degrees(math.atan2(other[1] - ep[1], other[0] - ep[0])) % 360.0
                vertex_clusters.append((ep, [(ang, sense_i)]))
    if len(uv_segments) > len(raw_uv_segments):
        vertex_clusters.extend(_collect_vertex_clusters(uv_segments))

    max_kawasaki_err = 0.0
    maekawa_violations = 0
    for anchor, rays in vertex_clusters:
        if not rays:
            continue
        rays.sort(key=lambda item: item[0])
        # Two collinear opposite rays (180 deg apart) represent a straight crease, not a vertex.
        if len(rays) == 2:
            sep = (rays[1][0] - rays[0][0]) % 360.0
            if abs(sep - 180.0) <= 1.5:
                continue
        angles: List[float] = []
        senses: List[int] = []
        for idx in range(len(rays)):
            a0 = rays[idx][0]
            a1 = rays[(idx + 1) % len(rays)][0]
            angles.append((a1 - a0) % 360.0)
            senses.append(rays[idx][1])
        vlabel = f"({anchor[0] * 1000.0:.1f}mm, {anchor[1] * 1000.0:.1f}mm)"
        k_ok, m_ok, k_err = check_vertex_kawasaki_maekawa(angles, senses)
        max_kawasaki_err = max(max_kawasaki_err, k_err)
        if len(rays) < 4 or len(rays) % 2 != 0:
            maekawa_violations += 1
            reasons.append(
                f"Invalid interior flat-fold vertex degree {len(rays)} at {vlabel}: "
                f"must be even and >= 4"
            )
            continue
        if not k_ok:
            reasons.append(
                f"Kawasaki flat-foldability violation at vertex {vlabel}: "
                f"alternating angle error {k_err:.2f} deg"
            )
        if not m_ok:
            maekawa_violations += 1
            reasons.append(f"Maekawa theorem violation at vertex {vlabel}: |M - V| != 2")

    flat_ok = (max_kawasaki_err <= 1.5) and (maekawa_violations == 0)
    return FoldabilityAuditResult(
        flat_foldable_ok=flat_ok,
        thickness_limit_ok=thickness_ok,
        kawasaki_max_error_deg=max_kawasaki_err,
        maekawa_violations=maekawa_violations,
        required_length_m=required_len,
        available_length_m=available_len,
        reasons=tuple(reasons),
    )


class ParametricOrigamiCompiler:
    """Compiles high-level parametric aircraft configs into ordered FoldStep sequences (9-15 steps for fold_count in [3, 5])."""

    def compile_steps(self, config: ParametricOrigamiConfig) -> List[FoldStep]:
        """Compile the configuration into an ordered list of FoldStep objects (9-15 steps for fold_count in [3, 5])."""
        p = compute_origami_layout_params(config)

        creases: List[Crease] = [
            Crease(
                key="body",
                p0=(p.keel_offset_u, 0.0),
                p1=(p.keel_offset_u, 1.0),
                angle_deg=p.body_angle,
                side=0,
                up=True,
                level=0,
                set_group_pair=("body_l", "body_r"),
                residual_deg=RESIDUAL_CREASE_DEG,
            ),
            Crease(
                key="corner_l",
                p0=p.crease_l[0],
                p1=p.crease_l[1],
                angle_deg=180.0,
                side=1,
                up=True,
                level=1,
                groups=("body_l",),
                set_group="flap_l",
            ),
            Crease(
                key="corner_r",
                p0=p.crease_r[0],
                p1=p.crease_r[1],
                angle_deg=180.0,
                side=1,
                up=False,
                level=1,
                groups=("body_r",),
                set_group="flap_r",
            ),
            Crease(
                key="collar_l",
                p0=p.collar_l[0],
                p1=p.collar_l[1],
                angle_deg=180.0,
                side=1,
                up=True,
                level=2,
                groups=("body_l", "flap_l"),
                set_group="collar_l",
            ),
            Crease(
                key="collar_r",
                p0=p.collar_r[0],
                p1=p.collar_r[1],
                angle_deg=180.0,
                side=1,
                up=False,
                level=2,
                groups=("body_r", "flap_r"),
                set_group="collar_r",
            ),
        ]

        if p.fold_count >= 4:
            # 4th fold: blunt nose-tip fold back (Nakamura/Suzanne-style forward CG concentration)
            creases.extend([
                Crease(
                    key="nose_lock_l",
                    p0=(p.keel_offset_u - 0.04, p.tip_v),
                    p1=(p.keel_offset_u, p.tip_v),
                    angle_deg=180.0,
                    side=1,
                    up=True,
                    level=3,
                    groups=("body_l", "flap_l", "collar_l"),
                    set_group="nose_tip_l",
                ),
                Crease(
                    key="nose_lock_r",
                    p0=(p.keel_offset_u + 0.04, p.tip_v),
                    p1=(p.keel_offset_u, p.tip_v),
                    angle_deg=180.0,
                    side=-1,
                    up=False,
                    level=3,
                    groups=("body_r", "flap_r", "collar_r"),
                    set_group="nose_tip_r",
                ),
            ])

        # Wings and control surfaces (single unified crease per side using body_l/r as depth-1 reference)
        left_stack = ("body_l", "flap_l", "collar_l", "nose_tip_l", "nose_rf_l", "nose_tuck_l")
        right_stack = ("body_r", "flap_r", "collar_r", "nose_tip_r", "nose_rf_r", "nose_tuck_r")
        wing_creases = [
            Crease(
                key="wing_l",
                p0=(p.wing_u, 0.0),
                p1=(p.wing_l_nose, 1.0),
                angle_deg=p.wing_angle,
                side=1,
                up=False,
                level=0,
                groups=left_stack,
                set_group="wing_l",
            ),
            Crease(
                key="wing_r",
                p0=(p.wing_r_nose, 0.0),
                p1=(p.wing_r_nose, 1.0),
                angle_deg=p.wing_angle,
                side=-1,
                up=False,
                level=0,
                groups=right_stack,
                set_group="wing_r",
            ),
        ]
        has_winglet_eff = p.has_winglet and p.winglet_v_top >= (p.elevon_v + 0.06)
        if has_winglet_eff:
            wing_creases.extend([
                Crease(
                    key="winglet_l",
                    p0=(p.winglet_u, 0.0),
                    p1=(p.winglet_u, p.winglet_v_top),
                    angle_deg=p.winglet_angle,
                    side=1,
                    up=True,
                    level=0,
                    groups=("wing_l",),
                    set_group="winglet_l",
                ),
                Crease(
                    key="winglet_r",
                    p0=(1.0 - p.winglet_u, 0.0),
                    p1=(1.0 - p.winglet_u, p.winglet_v_top),
                    angle_deg=p.winglet_angle,
                    side=-1,
                    up=True,
                    level=0,
                    groups=("wing_r",),
                    set_group="winglet_r",
                ),
            ])
        el_u_out = min(p.wing_u - 0.03, max(p.elevon_u_outer, p.winglet_u + 0.025)) if has_winglet_eff else p.elevon_u_outer
        wing_creases.extend([
            Crease(
                key="elevon_l",
                p0=(el_u_out, p.elevon_v),
                p1=(p.wing_u - 0.005, p.elevon_v),
                angle_deg=abs(p.elevon_left),
                side=-1,
                up=p.elevon_left >= 0,
                level=0,
                groups=("wing_l",),
                set_group="elevon_l",
            ),
            Crease(
                key="elevon_r",
                p0=(p.wing_r_nose + 0.005, p.elevon_v),
                p1=(1.0 - el_u_out, p.elevon_v),
                angle_deg=abs(p.elevon_right),
                side=-1,
                up=p.elevon_right >= 0,
                level=0,
                groups=("wing_r",),
                set_group="elevon_r",
            ),
        ])

        if p.fold_count >= 5:
            # 5th fold: reflect collar-aligned reinforce line into collar_l/r pre-image UV frame
            # Applied on flat nose pocket before wing_folds (SSOT with kernel_25d)
            from milcy.origami.kernel_25d import make_reflection_matrix, matvec3

            m_col = make_reflection_matrix(
                p.collar_l[0],
                (p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            c_du, c_dv = p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]
            b5 = (p.keel_offset_u - 0.01, min(p.tip_v - 0.03, p.tip_v2 + 0.20))
            rf_p0, rf_p1 = _clip_uv_segment(
                matvec3(m_col, (b5[0], b5[1], 1.0))[:2],
                matvec3(m_col, (b5[0] - 0.02 * c_du, b5[1] - 0.02 * c_dv, 1.0))[:2],
            )
            m_col_r = make_reflection_matrix(
                p.collar_r[0],
                (p.collar_r[1][0] - p.collar_r[0][0], p.collar_r[1][1] - p.collar_r[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            cr_du, cr_dv = p.collar_r[0][0] - p.collar_r[1][0], p.collar_r[0][1] - p.collar_r[1][1]
            b5_r = (p.keel_offset_u + 0.01, b5[1])
            rf_r1, rf_r0 = _clip_uv_segment(
                matvec3(m_col_r, (b5_r[0], b5_r[1], 1.0))[:2],
                matvec3(m_col_r, (b5_r[0] - 0.02 * cr_du, b5_r[1] - 0.02 * cr_dv, 1.0))[:2],
            )
            creases.extend([
                Crease(
                    key="nose_reinforce_l",
                    p0=rf_p0,
                    p1=rf_p1,
                    angle_deg=180.0,
                    side=-1,
                    up=True,
                    level=4,
                    groups=("collar_l",),
                    set_group="nose_rf_l",
                ),
                Crease(
                    key="nose_reinforce_r",
                    p0=rf_r0,
                    p1=rf_r1,
                    angle_deg=180.0,
                    side=-1,
                    up=False,
                    level=4,
                    groups=("collar_r",),
                    set_group="nose_rf_r",
                ),
            ])

        if p.fold_count >= 6:
            # 6th fold: reflect corner-flap tuck line into flap_l/r pre-image UV frame
            # Applied on flat nose pocket before wing_folds (SSOT with kernel_25d)
            from milcy.origami.kernel_25d import make_reflection_matrix, matvec3

            m_crn = make_reflection_matrix(
                p.crease_l[0],
                (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            c_du, c_dv = p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]
            b6 = (p.keel_offset_u - 0.02, p.eff_nose_v + 0.50 * (p.tip_v - p.eff_nose_v))
            tk_p0, tk_p1 = _clip_uv_segment(
                matvec3(m_crn, (b6[0], b6[1], 1.0))[:2],
                matvec3(m_crn, (b6[0] - 0.02 * c_du, b6[1] - 0.02 * c_dv, 1.0))[:2],
            )
            m_crn_r = make_reflection_matrix(
                p.crease_r[0],
                (p.crease_r[1][0] - p.crease_r[0][0], p.crease_r[1][1] - p.crease_r[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            cr_du, cr_dv = p.collar_r[0][0] - p.collar_r[1][0], p.collar_r[0][1] - p.collar_r[1][1]
            b6_r = (p.keel_offset_u + 0.02, b6[1])
            tk_r1, tk_r0 = _clip_uv_segment(
                matvec3(m_crn_r, (b6_r[0], b6_r[1], 1.0))[:2],
                matvec3(m_crn_r, (b6_r[0] - 0.02 * cr_du, b6_r[1] - 0.02 * cr_dv, 1.0))[:2],
            )
            creases.extend([
                Crease(
                    key="nose_tuck_l",
                    p0=tk_p0,
                    p1=tk_p1,
                    angle_deg=180.0,
                    side=-1,
                    up=True,
                    level=5,
                    groups=("flap_l",),
                    set_group="nose_tuck_l",
                ),
                Crease(
                    key="nose_tuck_r",
                    p0=tk_r0,
                    p1=tk_r1,
                    angle_deg=180.0,
                    side=-1,
                    up=False,
                    level=5,
                    groups=("flap_r",),
                    set_group="nose_tuck_r",
                ),
            ])

        creases.extend(wing_creases)
        g = genome_from_creases(creases, key="v3_origami")
        steps = list(g.steps)
        if len(steps) > MAX_FOLD_STEPS:
            steps = steps[:MAX_FOLD_STEPS]
        return steps

    def compile_macro_steps(self, config: ParametricOrigamiConfig):
        """Compatibility fallback to 2.5D kernel macro origami compiler."""
        from milcy.origami.kernel_25d import compile_macro_origami
        return compile_macro_origami(config)

def compile_steps(config: ParametricOrigamiConfig) -> List[FoldStep]:
    compiler = ParametricOrigamiCompiler()
    return compiler.compile_steps(config)


def compile_macro_steps(config: ParametricOrigamiConfig):
    compiler = ParametricOrigamiCompiler()
    return compiler.compile_macro_steps(config)
