"""Overlapping thin-shell closed-prism 3D STL exporter (non-single-manifold) for folded Milcy origami meshes.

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
    if mag < 1.0e-24 or not math.isfinite(mag):
        return np.array([0.0, 0.0, 0.0], dtype=float)
    return n / mag


def _polygon_to_shell_triangles(
    poly3d: Sequence[Sequence[float]],
    thickness_m: float,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Extrude a planar 3D polygon into an individual closed thin-shell prism (non-CSG)."""
    pts = np.asarray(poly3d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
        return []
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


def _validate_positive_thickness(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _coplanar_2d_overlap(pts_a: np.ndarray, pts_b: np.ndarray, n: np.ndarray, eps: float = 1.0e-4) -> bool:
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(n[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u = u / float(np.linalg.norm(u))
    v = np.cross(n, u)
    pa, pb = np.column_stack((pts_a @ u, pts_a @ v)), np.column_stack((pts_b @ u, pts_b @ v))
    for poly in (pa, pb):
        for e in np.roll(poly, -1, axis=0) - poly:
            mag = math.hypot(float(e[0]), float(e[1]))
            if mag < 1.0e-12:
                continue
            ax = np.array([-e[1] / mag, e[0] / mag])
            qa, qb = pa @ ax, pb @ ax
            if float(np.max(qa)) <= float(np.min(qb)) + eps or float(np.max(qb)) <= float(np.min(qa)) + eps:
                return False
    return True



def _csg_union_prisms(
    prism_groups: Sequence[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
) -> Optional[Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]]:
    """Boolean-union closed thin-shell prisms into a single watertight 2-manifold via optional manifold3d."""
    try:
        import manifold3d as m3d  # type: ignore[import-not-found]
    except ImportError:
        return None

    manifolds: List[Any] = []
    for tris in prism_groups:
        if not tris:
            continue
        vmap: Dict[Tuple[int, int, int], int] = {}
        verts: List[List[float]] = []
        f_idx: List[List[int]] = []
        for _, v0, v1, v2 in tris:
            idx3: List[int] = []
            for v in (v0, v1, v2):
                k = (round(float(v[0]) * 1e7), round(float(v[1]) * 1e7), round(float(v[2]) * 1e7))
                if k not in vmap:
                    vmap[k] = len(verts)
                    verts.append([float(v[0]), float(v[1]), float(v[2])])
                idx3.append(vmap[k])
            if len(set(idx3)) == 3:
                f_idx.append(idx3)
        if not f_idx:
            continue
        v_arr = np.asarray(verts, dtype=np.float32)
        f_arr = np.asarray(f_idx, dtype=np.uint32)
        m = m3d.Manifold(m3d.Mesh(vert_properties=v_arr, tri_verts=f_arr))
        if m.status() == m3d.Error.NoError and not m.is_empty():
            if float(m.volume()) < 0.0:
                m = m3d.Manifold(m3d.Mesh(vert_properties=v_arr, tri_verts=f_arr[:, [0, 2, 1]]))
            manifolds.append(m)
    if not manifolds:
        return None
    union = m3d.Manifold.batch_boolean(manifolds, m3d.OpType.Add)
    if union.status() != m3d.Error.NoError or union.is_empty():
        return None
    mesh = union.to_mesh()
    vp = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    tv = np.asarray(mesh.tri_verts, dtype=int)
    out_tris = [
        (n, vp[i0], vp[i1], vp[i2])
        for i0, i1, i2 in tv
        for n in (_unit_normal(vp[i0], vp[i1], vp[i2]),)
        if float(np.linalg.norm(n)) > 0.5
    ]
    return out_tris, {
        "csg_union_used": True, "watertight_2manifold": True,
        "manifold_genus": int(union.genus()), "volume_m3": float(union.volume()),
        "surface_area_m2": float(union.surface_area()), "component_count": int(len(union.decompose())),
    }


def export_faces_to_stl(
    faces: Sequence[object],
    out_stl_path: Path,
    thickness_m: float = 0.0012,
    solid_name: str = "milcy_origami",
    nose_thickness_m: Optional[float] = None,
    csg_union: bool = False,
    strict_csg: bool = False,
    z_keel_ref: Optional[float] = None,
) -> Dict[str, Any]:
    """Export FoldedFace sequence to an ASCII overlapping thin-shell closed-prism STL (non-single-manifold) with coplanar layer separation."""
    thickness_m = _validate_positive_thickness(thickness_m, "thickness_m")
    if nose_thickness_m is not None:
        nose_thickness_m = _validate_positive_thickness(nose_thickness_m, "nose_thickness_m")
    prism_groups: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    # Two-pass symmetric coplanar bucketing with AABB overlap clustering:
    # non-overlapping coplanar faces (e.g. flat left/right wings) stay unshifted,
    # while overlapping stacks (e.g. folded nose/keel) are partitioned symmetrically to nose_thickness_m.
    if z_keel_ref is None:
        body_zs = [
            float(pt[2])
            for face in faces
            if str(getattr(face, "group", "")) in ("body_l", "body_r")
            for pt in (getattr(face, "poly3d", None) or ())
        ]
        z_keel_ref = 0.5 * (min(body_zs) + max(body_zs)) if body_zs else 0.0
    z_keel_ref = 0.0 if abs(float(z_keel_ref)) < 1.0e-6 else float(z_keel_ref)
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
        if abs(float(n_canon[0])) > 1.0e-4:
            if n_canon[0] < 0.0:
                n_canon = -n_canon
        elif abs(float(n_canon[1])) > 1.0e-4:
            if n_canon[1] < 0.0:
                n_canon = -n_canon
        elif n_canon[2] * (1.0 if float(np.mean(pts[:, 2])) >= 0.0 else -1.0) < 0.0:
            n_canon = -n_canon
        d_plane = float(np.dot(n_canon, np.mean(pts, axis=0)))
        key = (
            int(round(n_canon[0] * 20.0)),
            int(round(n_canon[1] * 20.0)),
            int(round(n_canon[2] * 20.0)),
            int(round(d_plane * 500.0)),
        )
        grp = str(getattr(face, "group", ""))
        is_nose_keel = nose_thickness_m is not None and any(grp.startswith(pref) for pref in _NOSE_KEEL_GROUP_PREFIXES)
        if is_nose_keel and abs(float(n_canon[2])) > 0.85 and abs(float(np.mean(pts[:, 2])) - z_keel_ref) < 0.005:
            # Unify slightly V-tilted left/right center-keel layers into one symmetric z=z_keel_ref stack
            key = (0, 0, 20, 0)
            n_canon = np.array([0.0, 0.0, 1.0], dtype=float)
        bmin = np.min(pts, axis=0)
        bmax = np.max(pts, axis=0)
        bucket_entries.setdefault(key, []).append((pts, n_canon, is_nose_keel, bmin, bmax))

    if not math.isfinite(float(thickness_m)) or float(thickness_m) <= 0.0:
        raise ValueError(f"thickness_m must be finite and > 0, got {thickness_m!r}")
    if nose_thickness_m is not None and (not math.isfinite(float(nose_thickness_m)) or float(nose_thickness_m) <= 0.0):
        raise ValueError(f"nose_thickness_m must be finite and > 0, got {nose_thickness_m!r}")
    base_t = max(float(thickness_m), 5.0e-5)
    layer_sep = (0.85 * base_t) if csg_union else max(1.05 * base_t, 0.00018)
    for bkey, raw_entries in bucket_entries.items():
        if bkey == (0, 0, 20, 0):
            clusters = [[(e[0], e[1], e[2]) for e in raw_entries]]
        else:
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
                    pts_c, n_c = raw_entries[cur][0], raw_entries[cur][1]
                    ctr_c = np.mean(pts_c, axis=0)
                    for j in range(len(raw_entries)):
                        if visited[j]:
                            continue
                        pts_o, n_o = raw_entries[j][0], raw_entries[j][1]
                        if abs(float(np.dot(n_c, n_o))) > 0.99 and abs(float(np.dot(ctr_c - np.mean(pts_o, axis=0), n_c))) <= 2.0e-3 and _coplanar_2d_overlap(pts_c, pts_o, n_c):
                            visited[j] = True
                            comp_idxs.append(j)
                            queue.append(j)
                clusters.append([(raw_entries[k][0], raw_entries[k][1], raw_entries[k][2]) for k in sorted(comp_idxs)])

        for entries in clusters:
            n_stack = len(entries)
            if n_stack > 1:
                def _sig(e: Tuple[np.ndarray, np.ndarray, bool]) -> Tuple[float, float, float, float]:
                    q = e[0]
                    return (round(float(np.mean(q[:, 0])), 5), round(float(np.mean(q[:, 1])), 5), round(float(np.ptp(q[:, 0])), 5), round(float(np.ptp(q[:, 1])), 5))
                if bkey == (0, 0, 20, 0):
                    z_mid = float(np.mean([float(np.mean(e[0][:, 2])) for e in entries]))
                    left_e = sorted([e for e in entries if float(np.mean(e[0][:, 2])) < z_mid], key=_sig, reverse=True)
                    right_e = sorted([e for e in entries if float(np.mean(e[0][:, 2])) >= z_mid], key=_sig)
                    entries = left_e + right_e
                else:
                    entries = sorted(entries, key=_sig)
            has_nose = any(flag for _, _, flag in entries)
            if has_nose and nose_thickness_m is not None:
                total_t = max(base_t, float(nose_thickness_m))
                if n_stack == 1:
                    pts_0, _, _ = entries[0]
                    prism_groups.append(_polygon_to_shell_triangles(pts_0.tolist(), thickness_m=total_t))
                else:
                    # Partition total physical stack thickness continuously (stride <= 0.9*face_t)
                    # so stacked nose/keel layers form a gap-free solid envelope for snappyHexMesh
                    face_t = max(base_t, total_t / max(1.0, 0.9 * float(n_stack - 1) + 1.0))
                    stride = max(0.0, min(0.9 * face_t, (total_t - face_t) / float(n_stack - 1)))
                    n_ref = entries[0][1]
                    mid_d = z_keel_ref if bkey == (0, 0, 20, 0) else float(np.mean([float(np.dot(n_ref, np.mean(p, axis=0))) for p, _, _ in entries]))
                    for idx, (pts_k, n_canon, _) in enumerate(entries):
                        cur_d = float(np.dot(n_canon, np.mean(pts_k, axis=0)))
                        target_offset = (idx - 0.5 * (n_stack - 1)) * stride
                        shift = (mid_d - cur_d) + target_offset
                        pts_shifted = pts_k + shift * n_canon[None, :]
                        prism_groups.append(_polygon_to_shell_triangles(pts_shifted.tolist(), thickness_m=face_t))
            else:
                eff_sep = min(layer_sep, (0.8 * base_t) / float(n_stack - 1)) if (csg_union and n_stack > 1) else layer_sep
                for idx, (pts_k, n_canon, _) in enumerate(entries):
                    offset = (idx - 0.5 * (n_stack - 1)) * eff_sep if n_stack > 1 else 0.0
                    pts_shifted = pts_k + offset * n_canon[None, :] if offset != 0.0 else pts_k
                    prism_groups.append(_polygon_to_shell_triangles(pts_shifted.tolist(), thickness_m=base_t))

    all_tris = [tri for grp in prism_groups for tri in grp]
    if not all_tris:
        raise ValueError("No valid folded faces available to export to STL")

    csg_meta: Dict[str, Any] = {"csg_union_used": False, "watertight_2manifold": False}
    if csg_union:
        csg_res = _csg_union_prisms(prism_groups)
        if csg_res is not None:
            all_tris, csg_meta = csg_res
        elif strict_csg:
            raise RuntimeError("CSG boolean union requested with strict_csg=True, but manifold3d union failed or is unavailable")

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
        "thickness_m": float(base_t),
        "nose_thickness_m": max(base_t, float(nose_thickness_m)) if nose_thickness_m is not None else float(base_t),
        "bbox_min_m": [float(x) for x in bbox_min],
        "bbox_max_m": [float(x) for x in bbox_max],
        **csg_meta,
    }


def physical_paper_thickness_m(paper_gsm: float) -> float:
    """Estimate physical single-sheet thickness (m) from paper basis weight (ISO 536: 80 gsm ~ 0.10 mm)."""
    gsm = float(paper_gsm)
    if not math.isfinite(gsm) or gsm <= 0.0:
        raise ValueError(f"Invalid paper_gsm={paper_gsm!r}: must be finite and > 0")
    return max(5.0e-5, min(5.0e-4, gsm / 800_000.0))


def export_candidate_to_stl(
    candidate: AircraftCandidate,
    out_dir: Path,
    thickness_m: float = 0.0008,
    csg_union: bool = False,
    strict_csg: bool = False,
    use_physical_paper_thickness: bool = False,
) -> Tuple[Path, Path]:
    """Export an AircraftCandidate to `<cid>.stl` and `case_meta.json` for CFD."""
    phys_t = physical_paper_thickness_m(float(candidate.config.paper_gsm))
    if use_physical_paper_thickness:
        thickness_m = phys_t
    thickness_m = _validate_positive_thickness(thickness_m, "thickness_m")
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
    raw_body_zs = [
        float(pt[2])
        for f in folded.faces
        if str(getattr(f, "group", "")) in ("body_l", "body_r")
        for pt in (getattr(f, "poly3d", None) or ())
    ]
    raw_z_keel_ref = 0.5 * (min(raw_body_zs) + max(raw_body_zs)) if raw_body_zs else 0.0
    stl_stats = export_faces_to_stl(
        faces=sep_faces,
        out_stl_path=stl_path,
        thickness_m=thickness_m,
        solid_name=candidate.candidate_id.replace("-", "_"),
        nose_thickness_m=nose_t,
        csg_union=csg_union,
        strict_csg=strict_csg,
        z_keel_ref=raw_z_keel_ref,
    )

    meta_path = out_root / "case_meta.json"
    meta: Dict[str, Any] = {
        "candidate_id": candidate.candidate_id,
        "coordinate_system": {"+X": "forward", "+Y": "up", "+Z": "right"},
        "stl": stl_stats,
        "physical_paper_thickness_m": float(phys_t),
        "thickness_inflation_ratio": float(stl_stats["thickness_m"] / max(phys_t, 1.0e-9)),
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
