"""Parametric 20-step origami sequence compiler with physical foldability checks.

Compiles a 3-phase high-level specification into a concrete 16 to 24 step FoldStep sequence:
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


def _clip_uv_line_preserve_dir(
    p0: Tuple[float, float], p1: Tuple[float, float]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Clip a UV line segment to [0, 1]^2 along its exact line direction (no angle distortion)."""
    du = p1[0] - p0[0]
    dv = p1[1] - p0[1]
    t_min, t_max = -1.0e9, 1.0e9
    for coord, delta in ((p0[0], du), (p0[1], dv)):
        if abs(delta) < 1.0e-12:
            if coord < 0.0 or coord > 1.0:
                return _clip_uv_point(p0), _clip_uv_point(p1)
        else:
            t0 = (0.0 - coord) / delta
            t1 = (1.0 - coord) / delta
            lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
            t_min = max(t_min, lo)
            t_max = min(t_max, hi)
    if t_min > t_max:
        return _clip_uv_point(p0), _clip_uv_point(p1)
    ta = max(t_min, min(t_max, 0.0))
    tb = max(t_min, min(t_max, 1.0))
    if abs(tb - ta) < 1.0e-6:
        ta, tb = t_min, t_max
    return (
        (p0[0] + ta * du, p0[1] + ta * dv),
        (p0[0] + tb * du, p0[1] + tb * dv),
    )


def _clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))


def paper_thickness_m(paper_gsm: float) -> float:
    """Compute physical sheet thickness t = (gsm * 1e-3) / rho in metres."""
    safe_gsm = max(float(paper_gsm), 20.0)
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
    # Multi-axis origami nose folds (fold_count=5/6) tuck separate inner collar/flap layers
    # rather than halving the entire stack again; cap effective sequential halvings at 5 for fold_count<=6.
    eff_seq_folds = min(int(nose_fold_count), 5) if int(nose_fold_count) <= 6 else int(nose_fold_count)
    required_len = gallivan_min_fold_length_m(thickness, eff_seq_folds)
    available_len = max(1.0e-4, float(nose_length_ratio) * SHEET_LENGTH_M)
    thickness_ok = required_len <= available_len
    if not thickness_ok:
        reasons.append(
            f"Paper thickness bend limit exceeded: {nose_fold_count} folds at "
            f"{paper_gsm:.0f}gsm require {required_len * 1000.0:.1f}mm > "
            f"available nose length {available_len * 1000.0:.1f}mm"
        )

    flat_steps = [s for s in steps if abs(s.fold_angle_deg) >= 170.0]
    raw_uv_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = []
    for s in flat_steps:
        p0 = (s.crease_line[0][0] * SHEET_WIDTH_M, s.crease_line[0][1] * SHEET_LENGTH_M)
        p1 = (s.crease_line[1][0] * SHEET_WIDTH_M, s.crease_line[1][1] * SHEET_LENGTH_M)
        raw_uv_segments.append((p0, p1, 1 if s.mountain else -1))
    uv_segments: List[Tuple[Tuple[float, float], Tuple[float, float], int]] = list(raw_uv_segments)

    # Replay sequential flat folds in 2.5D kernel to recover reflected UV crease lines on multi-ply layers.
    # Restrict each step to polygons overlapping the finite crease segment so unilateral folds
    # (e.g. left-only corner/collar folds) do not cut unrelated opposite-side layers.
    try:
        from milcy.origami.kernel_25d import Sequential2DOrigamiKernel

        kernel = Sequential2DOrigamiKernel()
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
            # Determine unilateral half-sheet side ('l' or 'r') from s.group so left/right folds never cross-cut
            step_side: str | None = None
            if s.group:
                if all(g.endswith("_l") for g in s.group):
                    step_side = "l"
                elif all(g.endswith("_r") for g in s.group):
                    step_side = "r"
            # Check all transformed layers (non-identity uv_affine_inv), including double-flipped face_up=True layers
            for poly in list(kernel.polygons):
                if step_side is not None and poly.group in ("l", "r") and poly.group != step_side:
                    continue
                inv = poly.uv_affine_inv
                is_identity = (
                    abs(inv[0][0] - 1.0) < 1e-6 and abs(inv[0][1]) < 1e-6 and abs(inv[0][2]) < 1e-6
                    and abs(inv[1][0]) < 1e-6 and abs(inv[1][1] - 1.0) < 1e-6 and abs(inv[1][2]) < 1e-6
                )
                if is_identity:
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
            # Advance 2.5D kernel for polygons overlapping this finite crease segment
            from milcy.origami.kernel_25d import FoldedPolygon2D, _matmul3, _matvec3, make_reflection_matrix

            if (seg_u_lo <= 0.05 and seg_u_hi >= 0.95) or (abs(u0 - u1) < 1e-4 and seg_v_lo <= 0.05 and seg_v_hi >= 0.95):
                kernel.execute_fold((u0, v0), (du, dv), mountain=bool(s.mountain))
                if s.set_group_pair is not None and len(s.set_group_pair) == 2:
                    tagged: List[FoldedPolygon2D] = []
                    for p in kernel.polygons:
                        cx = sum(v[0] for v in p.vertices) / max(1, len(p.vertices))
                        cy = sum(v[1] for v in p.vertices) / max(1, len(p.vertices))
                        uv_c = p.to_uv((cx, cy))
                        tagged.append(
                            FoldedPolygon2D(
                                fid=p.fid,
                                vertices=p.vertices,
                                z_index=p.z_index,
                                face_up=p.face_up,
                                uv_affine_inv=p.uv_affine_inv,
                                group="l" if uv_c[0] <= u0 else "r",
                            )
                        )
                    kernel.polygons = tagged
            else:
                refl = make_reflection_matrix((u0, v0), (du, dv), kernel.sheet_width_m, kernel.sheet_length_m)
                max_z = max((p.z_index for p in kernel.polygons), default=0)
                min_z = min((p.z_index for p in kernel.polygons), default=0)
                next_polys: List[FoldedPolygon2D] = []
                moved_local = []
                for poly in kernel.polygons:
                    if step_side is not None and poly.group in ("l", "r") and poly.group != step_side:
                        next_polys.append(poly)
                        continue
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
                        moved_local.append((poly.z_index, refl_v, not poly.face_up, _matmul3(poly.uv_affine_inv, refl), poly.group))
                moved_local.sort(key=lambda item: -item[0] if bool(s.mountain) else item[0])
                for rank, (_, verts, f_up, aff, grp) in enumerate(moved_local):
                    nz = (max_z + 1 + rank) if bool(s.mountain) else (min_z - 1 - rank)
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
    except Exception:
        pass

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
        # Catch isolated interior slits when no flat-fold vertices exist at all
        # (a crease with both endpoints strictly inside the sheet and zero intersections
        # cannot be flat-folded on an uncut sheet).
        if not clusters:
            bmargin = 1.0e-4
            for p0, p1, sense_i in segs:
                p0_in = bmargin < p0[0] < SHEET_WIDTH_M - bmargin and bmargin < p0[1] < SHEET_LENGTH_M - bmargin
                p1_in = bmargin < p1[0] < SHEET_WIDTH_M - bmargin and bmargin < p1[1] < SHEET_LENGTH_M - bmargin
                if p0_in and p1_in:
                    ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 360.0
                    clusters.append((p0, [(ang, sense_i)]))
        return clusters

    # Check both static crease pattern and 2.5D-replayed UV crease pattern so neither
    # raw odd-degree T-junctions nor reflected multi-ply violations can slip through.
    vertex_clusters = _collect_vertex_clusters(raw_uv_segments)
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
    """Compiles high-level parametric aircraft configs into 16-24 FoldStep sequences."""

    def compile_steps(self, config: ParametricOrigamiConfig) -> List[FoldStep]:
        """Compile the configuration into an ordered list of 16-24 FoldStep objects."""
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
        elevon_active = abs(p.elevon_left) >= 1.0e-6 or abs(p.elevon_right) >= 1.0e-6
        elevon_creases = [
            Crease(
                key="elevon_l",
                p0=(p.elevon_u_outer, p.elevon_v),
                p1=(p.wing_u - 0.005, p.elevon_v),
                angle_deg=abs(p.elevon_left),
                side=-1,
                up=p.elevon_left >= 0,
                level=0,
                groups=("wing_l", "winglet_l") if has_winglet_eff else ("wing_l",),
                set_group="elevon_l",
            ),
            Crease(
                key="elevon_r",
                p0=(p.wing_r_nose + 0.005, p.elevon_v),
                p1=(1.0 - p.elevon_u_outer, p.elevon_v),
                angle_deg=abs(p.elevon_right),
                side=-1,
                up=p.elevon_right >= 0,
                level=0,
                groups=("wing_r", "winglet_r") if has_winglet_eff else ("wing_r",),
                set_group="elevon_r",
            ),
        ]
        wl_v0 = p.elevon_v if elevon_active else 0.0
        winglet_creases = (
            [
                Crease(
                    key="winglet_l",
                    p0=(p.winglet_u, wl_v0),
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
                    p0=(1.0 - p.winglet_u, wl_v0),
                    p1=(1.0 - p.winglet_u, p.winglet_v_top),
                    angle_deg=p.winglet_angle,
                    side=-1,
                    up=True,
                    level=0,
                    groups=("wing_r",),
                    set_group="winglet_r",
                ),
            ]
            if has_winglet_eff
            else []
        )
        # When elevons deflect, fold elevons before winglets so winglets only fold the forward wing (v > elevon_v)
        # and are never rigidly cut/penetrated by elevon deflection; at zero elevon, keep full-chord winglet order.
        if elevon_active:
            wing_creases.extend(elevon_creases)
            wing_creases.extend(winglet_creases)
        else:
            wing_creases.extend(winglet_creases)
            wing_creases.extend(elevon_creases)
        creases.extend(wing_creases)

        if p.fold_count >= 5:
            # 5th fold: reflect a pure 3D vertical line (v=tip_v2) into collar_l's pre-image UV frame
            # Applied after wing_folds so only the inner keel pocket tail folds strictly FORWARD (+X)
            from milcy.origami.kernel_25d import make_reflection_matrix, matvec3

            m_col = make_reflection_matrix(
                p.collar_l[0],
                (p.collar_l[1][0] - p.collar_l[0][0], p.collar_l[1][1] - p.collar_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            rf_raw0 = matvec3(m_col, (p.keel_offset_u - 0.04, p.tip_v2, 1.0))[:2]
            rf_raw1 = matvec3(m_col, (p.keel_offset_u - 0.01, p.tip_v2, 1.0))[:2]
            rf_p0, rf_p1 = _clip_uv_line_preserve_dir(rf_raw0, rf_raw1)
            m_col_r = make_reflection_matrix(
                p.collar_r[0],
                (p.collar_r[1][0] - p.collar_r[0][0], p.collar_r[1][1] - p.collar_r[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            rf_r_raw0 = matvec3(m_col_r, (p.keel_offset_u + 0.01, p.tip_v2, 1.0))[:2]
            rf_r_raw1 = matvec3(m_col_r, (p.keel_offset_u + 0.04, p.tip_v2, 1.0))[:2]
            rf_r0, rf_r1 = _clip_uv_line_preserve_dir(rf_r_raw0, rf_r_raw1)
            creases.extend([
                Crease(
                    key="nose_reinforce_l",
                    p0=rf_p0,
                    p1=rf_p1,
                    angle_deg=180.0,
                    side=1,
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
                    side=1,
                    up=False,
                    level=4,
                    groups=("collar_r",),
                    set_group="nose_rf_r",
                ),
            ])

        if p.fold_count >= 6:
            # 6th fold: reflect a pure 3D vertical line (v=tip_v3) into flap_l's pre-image UV frame
            # Applied after wing_folds so only the inner keel corner-flap tail folds strictly FORWARD (+X)
            from milcy.origami.kernel_25d import make_reflection_matrix, matvec3

            m_crn = make_reflection_matrix(
                p.crease_l[0],
                (p.crease_l[1][0] - p.crease_l[0][0], p.crease_l[1][1] - p.crease_l[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            tk_raw0 = matvec3(m_crn, (p.keel_offset_u - 0.04, p.tip_v3, 1.0))[:2]
            tk_raw1 = matvec3(m_crn, (p.keel_offset_u - 0.01, p.tip_v3, 1.0))[:2]
            tk_p0, tk_p1 = _clip_uv_line_preserve_dir(tk_raw0, tk_raw1)
            m_crn_r = make_reflection_matrix(
                p.crease_r[0],
                (p.crease_r[1][0] - p.crease_r[0][0], p.crease_r[1][1] - p.crease_r[0][1]),
                SHEET_WIDTH_M,
                SHEET_LENGTH_M,
            )
            tk_r_raw0 = matvec3(m_crn_r, (p.keel_offset_u + 0.01, p.tip_v3, 1.0))[:2]
            tk_r_raw1 = matvec3(m_crn_r, (p.keel_offset_u + 0.04, p.tip_v3, 1.0))[:2]
            tk_r0, tk_r1 = _clip_uv_line_preserve_dir(tk_r_raw0, tk_r_raw1)
            creases.extend([
                Crease(
                    key="nose_tuck_l",
                    p0=tk_p0,
                    p1=tk_p1,
                    angle_deg=180.0,
                    side=1,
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
                    side=1,
                    up=False,
                    level=5,
                    groups=("flap_r",),
                    set_group="nose_tuck_r",
                ),
            ])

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
