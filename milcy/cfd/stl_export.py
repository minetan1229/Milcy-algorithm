"""Watertight thin-shell 3D STL exporter for folded Milcy origami meshes.

Coordinate convention (matching milcy.origami.domain / milcy.aero.vlm):
  - +X : forward (nose direction)
  - +Y : up (lift direction)
  - +Z : right (spanwise)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from milcy.interfaces import AircraftCandidate
from milcy.origami.compiler import folded_nose_thickness_m
from milcy.origami.genome import fold_genome, separated_polygons


_NOSE_KEEL_GROUP_PREFIXES: Tuple[str, ...] = ("body_", "flap_", "collar_", "nose_", "keel_")


def _unit_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    n = np.cross(v1 - v0, v2 - v0)
    mag = float(np.linalg.norm(n))
    if mag < 1.0e-12 or not math.isfinite(mag):
        return np.array([0.0, 0.0, 0.0], dtype=float)
    return n / mag


def _polygon_to_shell_triangles(
    poly3d: Sequence[Sequence[float]],
    thickness_m: float,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extrude a planar 3D polygon into a closed watertight thin-shell prism."""
    pts = np.asarray(poly3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return []
    # Rotate vertex ring to a z-mirror-invariant starting vertex so fan triangulation is left-right symmetric
    start_idx = min(
        range(len(pts)),
        key=lambda i: (round(float(pts[i, 0]), 6), round(abs(float(pts[i, 2])), 6), round(float(pts[i, 1]), 6)),
    )
    if start_idx != 0:
        pts = np.roll(pts, -start_idx, axis=0)
    # Compute robust polygon normal via Newell's method
    normal = np.zeros(3, dtype=float)
    m = len(pts)
    for k in range(m):
        p_curr = pts[k]
        p_next = pts[(k + 1) % m]
        normal[0] += (p_curr[1] - p_next[1]) * (p_curr[2] + p_next[2])
        normal[1] += (p_curr[2] - p_next[2]) * (p_curr[0] + p_next[0])
        normal[2] += (p_curr[0] - p_next[0]) * (p_curr[1] + p_next[1])
    n_mag = float(np.linalg.norm(normal))
    if n_mag < 1.0e-12 or not math.isfinite(n_mag):
        return []
    normal = normal / n_mag

    half_t = 0.5 * max(float(thickness_m), 1.0e-5)
    top = pts + half_t * normal[None, :]
    bot = pts - half_t * normal[None, :]

    tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # Fan triangulation for top (+normal) and bottom (-normal, reversed winding)
    for k in range(1, m - 1):
        nt = _unit_normal(top[0], top[k], top[k + 1])
        if float(np.linalg.norm(nt)) > 0.5:
            if float(np.dot(nt, normal)) < 0.0:
                tris.append((-nt, top[0], top[k + 1], top[k]))
            else:
                tris.append((nt, top[0], top[k], top[k + 1]))

        nb = _unit_normal(bot[0], bot[k + 1], bot[k])
        if float(np.linalg.norm(nb)) > 0.5:
            if float(np.dot(nb, -normal)) < 0.0:
                tris.append((-nb, bot[0], bot[k], bot[k + 1]))
            else:
                tris.append((nb, bot[0], bot[k + 1], bot[k]))

    # Side-wall closing quads along perimeter edges with exact geometric outward normal (edge x normal)
    for k in range(m):
        kn = (k + 1) % m
        a_top, b_top = top[k], top[kn]
        a_bot, b_bot = bot[k], bot[kn]
        out_hint = np.cross(pts[kn] - pts[k], normal)
        n1 = _unit_normal(a_top, a_bot, b_bot)
        if float(np.linalg.norm(n1)) > 0.5:
            if float(np.dot(n1, out_hint)) < 0.0:
                tris.append((-n1, a_top, b_bot, a_bot))
            else:
                tris.append((n1, a_top, a_bot, b_bot))
        n2 = _unit_normal(a_top, b_bot, b_top)
        if float(np.linalg.norm(n2)) > 0.5:
            if float(np.dot(n2, out_hint)) < 0.0:
                tris.append((-n2, a_top, b_top, b_bot))
            else:
                tris.append((n2, a_top, b_bot, b_top))

    return tris


def _newell_normal(pts: np.ndarray) -> np.ndarray:
    normal = np.zeros(3, dtype=float)
    m = len(pts)
    for k in range(m):
        p_curr = pts[k]
        p_next = pts[(k + 1) % m]
        normal[0] += (p_curr[1] - p_next[1]) * (p_curr[2] + p_next[2])
        normal[1] += (p_curr[2] - p_next[2]) * (p_curr[0] + p_next[0])
        normal[2] += (p_curr[0] - p_next[0]) * (p_curr[1] + p_next[1])
    mag = float(np.linalg.norm(normal))
    if mag < 1.0e-12 or not math.isfinite(mag):
        return np.zeros(3, dtype=float)
    return normal / mag


def export_faces_to_stl(
    faces: Sequence[object],
    out_stl_path: Path,
    thickness_m: float = 0.0012,
    solid_name: str = "milcy_origami",
    nose_thickness_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Export FoldedFace sequence to an ASCII watertight thin-shell STL file with coplanar layer separation."""
    all_tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    # Two-pass symmetric coplanar bucketing with AABB overlap clustering:
    # non-overlapping coplanar faces (e.g. flat left/right wings) stay unshifted,
    # while overlapping stacks (e.g. folded nose/keel) are partitioned symmetrically to nose_thickness_m.
    bucket_entries: Dict[Tuple[int, int, int, int], List[Tuple[np.ndarray, np.ndarray, bool, np.ndarray, np.ndarray]]] = {}
    for face in faces:
        poly = getattr(face, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            continue
        n = _newell_normal(pts)
        if float(np.linalg.norm(n)) < 0.5:
            continue
        n_canon = n.copy()
        for ax in range(3):
            if abs(n_canon[ax]) > 1.0e-4:
                if n_canon[ax] < 0.0:
                    n_canon = -n_canon
                break
        d_plane = float(np.dot(n_canon, np.mean(pts, axis=0)))
        key = (
            int(round(n_canon[0] * 20.0)),
            int(round(n_canon[1] * 20.0)),
            int(round(n_canon[2] * 20.0)),
            int(round(d_plane * 500.0)),
        )
        grp = str(getattr(face, "group", ""))
        is_nose_keel = nose_thickness_m is not None and any(grp.startswith(pref) for pref in _NOSE_KEEL_GROUP_PREFIXES)
        if is_nose_keel and abs(float(n_canon[2])) > 0.85 and abs(float(np.mean(pts[:, 2]))) < 0.005:
            # Unify slightly V-tilted left/right center-keel layers into one symmetric z=0 stack
            key = (0, 0, 20, 0)
            n_canon = np.array([0.0, 0.0, 1.0], dtype=float)
        bmin = np.min(pts, axis=0)
        bmax = np.max(pts, axis=0)
        bucket_entries.setdefault(key, []).append((pts, n_canon, is_nose_keel, bmin, bmax))

    base_t = max(float(thickness_m), 1.0e-4)
    layer_sep = max(1.05 * base_t, 0.00018)
    for bkey, raw_entries in bucket_entries.items():
        if bkey == (0, 0, 20, 0):
            clusters = [[(e[0], e[1], e[2]) for e in raw_entries]]
        else:
            # Project each coplanar polygon onto an orthonormal 2D tangent basis (u_hat, v_hat)
            # perpendicular to the bucket normal so axis-aligned sheets (e.g. dihedral=0) cluster properly.
            n_ref = np.asarray(raw_entries[0][1], dtype=np.float64)
            n_norm = float(np.linalg.norm(n_ref))
            n_ref = n_ref / n_norm if n_norm > 1.0e-12 else np.array([0.0, 1.0, 0.0])
            ref_ax = np.array([1.0, 0.0, 0.0]) if abs(float(n_ref[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
            u_hat = np.cross(n_ref, ref_ax)
            u_hat = u_hat / max(float(np.linalg.norm(u_hat)), 1.0e-12)
            v_hat = np.cross(n_ref, u_hat)
            uv_bounds = []
            for e in raw_entries:
                pts_e = e[0]
                us = pts_e @ u_hat
                vs = pts_e @ v_hat
                uv_bounds.append((float(np.min(us)), float(np.max(us)), float(np.min(vs)), float(np.max(vs))))

            visited = [False] * len(raw_entries)
            clusters = []
            for i in range(len(raw_entries)):
                if visited[i]:
                    continue
                comp_idxs = [i]
                visited[i] = True
                queue = [i]
                while queue:
                    cur = queue.pop()
                    cu_min, cu_max, cv_min, cv_max = uv_bounds[cur]
                    for j in range(len(raw_entries)):
                        if visited[j]:
                            continue
                        ou_min, ou_max, ov_min, ov_max = uv_bounds[j]
                        if (
                            cu_min <= ou_max - 1.0e-4
                            and cu_max >= ou_min + 1.0e-4
                            and cv_min <= ov_max - 1.0e-4
                            and cv_max >= ov_min + 1.0e-4
                        ):
                            visited[j] = True
                            comp_idxs.append(j)
                            queue.append(j)
                def _sym_sort_key(idx_k: int) -> tuple[float, float, float]:
                    pts_k = raw_entries[idx_k][0]
                    # Strictly z-mirror-invariant geometric key (x, |z|, area) so left/right wings get identical offsets
                    c_k = np.mean(pts_k, axis=0)
                    v1 = pts_k[1:] - pts_k[0]
                    area_k = 0.5 * float(np.sum(np.linalg.norm(np.cross(v1[:-1], v1[1:]), axis=1))) if len(pts_k) >= 3 else 0.0
                    return (round(float(c_k[0]), 5), round(abs(float(c_k[2])), 5), round(area_k, 7))
                clusters.append([(raw_entries[k][0], raw_entries[k][1], raw_entries[k][2]) for k in sorted(comp_idxs, key=_sym_sort_key)])

        for entries in clusters:
            n_stack = len(entries)
            has_nose = any(flag for _, _, flag in entries)
            if has_nose and nose_thickness_m is not None:
                total_t = max(base_t, float(nose_thickness_m))
                if n_stack == 1:
                    pts_0, _, _ = entries[0]
                    all_tris.extend(_polygon_to_shell_triangles(pts_0.tolist(), thickness_m=total_t))
                else:
                    # Partition total physical stack thickness continuously (stride <= 0.9*face_t)
                    # so stacked nose/keel layers form a gap-free solid envelope for snappyHexMesh
                    face_t = max(base_t, total_t / max(1.0, 0.9 * float(n_stack - 1) + 1.0))
                    stride = max(0.0, min(0.9 * face_t, (total_t - face_t) / float(n_stack - 1)))
                    n_ref = entries[0][1]
                    mid_d = float(np.mean([float(np.dot(n_ref, np.mean(p, axis=0))) for p, _, _ in entries]))
                    for idx, (pts_k, n_canon, _) in enumerate(entries):
                        cur_d = float(np.dot(n_canon, np.mean(pts_k, axis=0)))
                        target_offset = (idx - 0.5 * (n_stack - 1)) * stride
                        shift = (mid_d - cur_d) + target_offset
                        pts_shifted = pts_k + shift * n_canon[None, :]
                        all_tris.extend(_polygon_to_shell_triangles(pts_shifted.tolist(), thickness_m=face_t))
            else:
                n_ref_b = entries[0][1]
                bucket_mid_d = float(
                    np.mean([float(np.dot(n_ref_b, np.mean(e[0], axis=0))) for e in raw_entries])
                )
                for idx, (pts_k, n_canon, _) in enumerate(entries):
                    if n_stack > 1:
                        cur_d = float(np.dot(n_canon, np.mean(pts_k, axis=0)))
                        offset = (idx - 0.5 * (n_stack - 1)) * layer_sep
                        shift = (bucket_mid_d - cur_d) + offset
                        pts_shifted = pts_k + shift * n_canon[None, :]
                    else:
                        pts_shifted = pts_k
                    all_tris.extend(_polygon_to_shell_triangles(pts_shifted.tolist(), thickness_m=base_t))

    if not all_tris:
        raise ValueError("No valid folded faces available to export to STL")

    out_path = Path(out_stl_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verts = np.vstack([np.vstack([v0, v1, v2]) for _, v0, v1, v2 in all_tris])
    bbox_min = np.min(verts, axis=0)
    bbox_max = np.max(verts, axis=0)

    lines: List[str] = [f"solid {solid_name}"]
    for n, v0, v1, v2 in all_tris:
        lines.append(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.8e} {v0[1]:.8e} {v0[2]:.8e}")
        lines.append(f"      vertex {v1[0]:.8e} {v1[1]:.8e} {v1[2]:.8e}")
        lines.append(f"      vertex {v2[0]:.8e} {v2[1]:.8e} {v2[2]:.8e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}\n")
    out_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "stl_path": str(out_path),
        "triangle_count": len(all_tris),
        "thickness_m": float(thickness_m),
        "nose_thickness_m": float(nose_thickness_m) if nose_thickness_m is not None else float(thickness_m),
        "bbox_min_m": [float(x) for x in bbox_min],
        "bbox_max_m": [float(x) for x in bbox_max],
    }


def export_candidate_to_stl(
    candidate: AircraftCandidate,
    out_dir: Path,
    thickness_m: float = 0.0008,
) -> Tuple[Path, Path]:
    """Export an AircraftCandidate to `<cid>.stl` and `case_meta.json` for CFD."""
    geom = candidate.geometry
    if geom is None:
        raise ValueError(f"Candidate {candidate.candidate_id} has no compiled AirframeGeometry")

    raw_cache: Any = getattr(candidate, "_folded_cache", None)
    if isinstance(raw_cache, tuple) and len(raw_cache) == 2 and raw_cache[0] == candidate.config:
        folded: Any = raw_cache[1]
    else:
        folded = None
    if folded is None:
        if candidate.raw_genome is None:
            raise ValueError(f"Candidate {candidate.candidate_id} has no raw_genome to fold")
        folded = fold_genome(candidate.raw_genome, paper_gsm=float(candidate.config.paper_gsm))
        setattr(candidate, "_folded_cache", (candidate.config, folded))

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stl_path = out_root / f"{candidate.candidate_id}.stl"
    # Separate overlapping nose/keel layers before shell extrusion to prevent coincident mid-planes
    sep_map = separated_polygons(folded, alpha=0.05)
    nose_t = folded_nose_thickness_m(
        paper_gsm=float(candidate.config.paper_gsm),
        fold_count=int(getattr(candidate.config.nose, "fold_count", 4)),
        min_thickness_m=thickness_m,
    )
    sep_faces = [
        type("_SepFace", (), {"poly3d": sep_map.get(f.fid, f.poly3d), "group": getattr(f, "group", "")})()
        for f in folded.faces
    ]
    stl_stats = export_faces_to_stl(
        faces=sep_faces,
        out_stl_path=stl_path,
        thickness_m=thickness_m,
        solid_name=candidate.candidate_id.replace("-", "_"),
        nose_thickness_m=nose_t,
    )

    meta_path = out_root / "case_meta.json"
    meta: Dict[str, Any] = {
        "candidate_id": candidate.candidate_id,
        "coordinate_system": {"+X": "forward", "+Y": "up", "+Z": "right"},
        "stl": stl_stats,
        "ref_area_m2": float(geom.planform_area_m2 or geom.wing_area_m2),
        "ref_chord_m": float(geom.chord_m),
        "ref_span_m": float(geom.wingspan_m),
        "mass_kg": float(geom.mass_kg),
        "cg_m": [float(x) for x in geom.cg_m],
        "nose_ballast_g": float(getattr(candidate.config.nose, "nose_ballast_g", 0.0)),
        "vlm_polar": dict(candidate.metadata.get("vlm_polar", {})),
        "config": asdict(candidate.config),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return stl_path, meta_path
