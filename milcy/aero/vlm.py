"""3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver for folded origami.

Coordinate convention matches ``milcy.origami.domain.FoldedFace.poly3d``:
  - +X : forward (nose direction)
  - +Y : up (lift direction)
  - +Z : spanwise (symmetric wingspan)

AIC and trailing-wake matrices are built with fully vectorized (N, N, 3) tensor
broadcasting on NumPy (CPU) or CuPy (CUDA GPU) via ``milcy.aero.backend``.

Navigation Guide:
  - Entry point: VLMSolver.evaluate_mesh() -> VLMPolar (CL, CDi, Cm, lateral derivatives, static margin)
  - Panel extraction: extract_vlm_panels_from_faces() + _estimate_lateral_derivatives_full()
  - Calibration: loads config/cfd_calibration.json via milcy/cfd/calibration.py
  - Backend: CPU (NumPy) / CUDA GPU (CuPy) via milcy/aero/backend.py
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from milcy.aero.aero_model import induced_k_effective, low_ar_cl_scale, polhamus_kv_effective
from milcy.aero.backend import ComputeBackend, resolve_backend
from milcy.cfd.calibration import CFDCalibrationProfile, load_calibration_profile


@dataclass(frozen=True)
class VLMPanel:
    """Single 3D horseshoe-vortex aerodynamic panel."""

    bound_a: np.ndarray        # Quarter-chord left/start vertex (3,)
    bound_b: np.ndarray        # Quarter-chord right/end vertex (3,)
    collocation: np.ndarray    # Three-quarter-chord control point (3,)
    normal: np.ndarray         # Unit surface normal pointing roughly +Y (3,)
    area: float                # Panel area [m^2]
    chord: float               # Local panel streamwise chord [m]


@dataclass(frozen=True)
class VLMPolar:
    """Aerodynamic polar extracted directly from 3D VLM evaluation of a folded mesh."""

    cl0: float
    cl_alpha: float            # [1/rad]
    cm0: float
    cm_alpha: float            # [1/rad] (negative = pitch-stable)
    cd0: float                 # Viscous skin-friction + form drag floor
    induced_k: float           # Effective k in C_Di = k * C_L^2
    cl_max: float
    stall_alpha_deg: float
    panel_count: int
    ref_area_m2: float
    ref_chord_m: float
    ref_span_m: float
    static_margin_norm: float  # Normalized [0, 1] static pitch stability (0.0 when unstable)
    dihedral_deg: float = 0.0
    elevon_deg: float = 0.0
    cl_roll0: float = 0.0      # Zero-sideslip asymmetric roll moment coeff
    cn_yaw0: float = 0.0       # Zero-sideslip asymmetric yaw moment coeff
    cn_beta: float = -0.08     # Directional stability derivative (<0 = weathercock stable in +Y up)
    cy_beta: float = -0.25     # Sideforce derivative (<0 opposes positive sideslip)
    cl_beta: Optional[float] = None  # Dihedral + vertical-surface roll-sideslip derivative
    polhamus_kv: float = 0.0         # Polhamus leading-edge vortex lift coefficient (low-AR delta)
    cm_q: float = -0.95              # Pitch damping derivative (empirical/strip-theory baseline; uncalibrated by steady CFD)
    cl_p: float = -0.50              # Roll damping derivative (empirical/strip-theory baseline; uncalibrated by steady CFD)
    cn_r: float = -0.22              # Yaw damping derivative (empirical/strip-theory baseline; uncalibrated by steady CFD)
    ref_speed_mps: float = 8.0       # Reference speed at which cd0 was evaluated
    cd0_re_exp: float = 0.35         # Reynolds scaling exponent for dynamic cd0
    x_ac_shift_c: float = 0.0        # Calibrated aerodynamic center shift (synced with calibration.py)
    polhamus_cm_coeff: float = 0.08  # Leading-edge vortex pitch-moment coupling dCm/dCL_vortex
    cm_alpha_dot: float = -0.20      # Unsteady downwash-lag pitch damping derivative
    valid: bool = True         # False for degenerate non-lifting meshes



_TriCache = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _triangulate_faces(faces: Sequence[object]) -> _TriCache:
    """Single-pass triangulation of folded 3D faces with vectorized explicit 3-component normals.

    Returns ``(tris, n_vec, n_mag, z_mean, is_winglet)`` where:
      - ``tris``: (K, 3, 3) triangle vertices
      - ``n_vec``: (K, 3) unnormalized cross-product normals (v1-v0) x (v2-v0)
      - ``n_mag``: (K,) ||n_vec||
      - ``z_mean``: (K,) mean z-coordinate of each triangle
      - ``is_winglet``: (K,) bool mask for faces whose group starts with 'winglet'
    """
    tri_list: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []
    wl_flags: List[bool] = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        is_wl = str(getattr(f, "group", "")).startswith("winglet")
        v0 = poly[0]
        if len(v0) != 3:
            continue
        p0 = (float(v0[0]), float(v0[1]), float(v0[2]))
        for k in range(1, len(poly) - 1):
            vk = poly[k]
            vk1 = poly[k + 1]
            tri_list.append((
                p0,
                (float(vk[0]), float(vk[1]), float(vk[2])),
                (float(vk1[0]), float(vk1[1]), float(vk1[2])),
            ))
            wl_flags.append(is_wl)
    if not tri_list:
        empty3 = np.empty((0, 3), dtype=np.float64)
        return (
            np.empty((0, 3, 3), dtype=np.float64),
            empty3,
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=bool),
        )
    tris = np.asarray(tri_list, dtype=np.float64)
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    nx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    ny = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    n_vec = np.stack([nx, ny, nz], axis=-1)
    n_mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    z_mean = (tris[:, 0, 2] + tris[:, 1, 2] + tris[:, 2, 2]) / 3.0
    return tris, n_vec, n_mag, z_mean, np.asarray(wl_flags, dtype=bool)


def _point_in_tri_xz(px: float, pz: float, tri: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Return barycentric weights (u, v, w) if (px, pz) lies inside tri projected to X-Z."""
    x0, z0 = float(tri[0, 0]), float(tri[0, 2])
    x1, z1 = float(tri[1, 0]), float(tri[1, 2])
    x2, z2 = float(tri[2, 0]), float(tri[2, 2])
    det = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2)
    if abs(det) < 1e-12:
        return None
    u = ((z1 - z2) * (px - x2) + (x2 - x1) * (pz - z2)) / det
    v = ((z2 - z0) * (px - x2) + (x0 - x2) * (pz - z2)) / det
    w = 1.0 - u - v
    if u >= -1e-6 and v >= -1e-6 and w >= -1e-6:
        return u, v, w
    return None


def _estimate_lateral_derivatives_full(
    faces: Sequence[object],
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_span_m: float,
    dihedral_deg: float = 0.0,
    _tri_cache: Optional[_TriCache] = None,
) -> Tuple[float, float, float, float]:
    """Derive (cn_beta, cy_beta, cl_beta) from vertical keel and winglet 3D surfaces.

    Coordinate frame: +X forward, +Y up, +Z right.
    Partitions vertical-projected triangles into left (z < -1cm), center keel (|z| <= 1cm),
    and right (z > 1cm) zones, deduplicating stacked paper layers via X-Y silhouette cells
    while preserving both left and right winglets.
    """
    s_ref = max(float(ref_area_m2), 1.0e-4)
    b_ref = max(float(ref_span_m), 1.0e-3)
    cg_x, cg_y = float(cg_m[0]), float(cg_m[1])

    tris, n_vec, n_mag, z_mean, _ = _tri_cache if _tri_cache is not None else _triangulate_faces(faces)
    sv_total = 0.0
    cy_beta_accum = 0.0
    moment_yaw_arm = 0.0        # sum(cl_alpha_v * Sv * (cg_x - x_v)): positive when behind CG -> cn_beta < 0
    moment_yaw_damp_arm = 0.0   # sum(cl_alpha_v * Sv * (cg_x - x_v)^2): quadratic moment arm for Cn_r
    moment_roll_arm = 0.0       # sum(cl_alpha_v * Sv * (y_v - cg_y)): positive when above CG -> cl_beta < 0

    if tris.shape[0] > 0:
        valid_area = (0.5 * n_mag) >= 1.0e-6
        safe_mag = np.where(valid_area, n_mag, 1.0)
        nz_abs = np.abs(n_vec[:, 2]) / safe_mag
        w_vert_all = np.where(valid_area, np.clip((nz_abs - 0.55) / 0.25, 0.0, 1.0), 0.0)
        keep_vert = w_vert_all > 1.0e-6
    else:
        w_vert_all = np.empty((0,), dtype=np.float64)
        keep_vert = np.empty((0,), dtype=bool)

    zone_masks = (
        ("left", keep_vert & (z_mean < -0.01)),
        ("center", keep_vert & (z_mean >= -0.01) & (z_mean <= 0.01)),
        ("right", keep_vert & (z_mean > 0.01)),
    )

    for zone_name, zmask in zone_masks:
        if not np.any(zmask):
            continue
        z_tris = tris[zmask]
        z_wv = w_vert_all[zmask]
        x_lo, x_hi = float(np.min(z_tris[:, :, 0])), float(np.max(z_tris[:, :, 0]))
        y_lo, y_hi = float(np.min(z_tris[:, :, 1])), float(np.max(z_tris[:, :, 1]))
        if (x_hi - x_lo) < 1.0e-4 or (y_hi - y_lo) < 1.0e-4:
            continue

        nx_g, ny_g = 24, 12
        dx = (x_hi - x_lo) / nx_g
        dy = (y_hi - y_lo) / ny_g
        gx = np.linspace(x_lo + 0.5 * dx, x_hi - 0.5 * dx, nx_g)
        gy = np.linspace(y_lo + 0.5 * dy, y_hi - 0.5 * dy, ny_g)
        px_grid, py_grid = np.meshgrid(gx, gy)
        px_flat = px_grid.ravel()
        py_flat = py_grid.ravel()

        x0, y0 = z_tris[:, 0, 0][None, :], z_tris[:, 0, 1][None, :]
        x1, y1 = z_tris[:, 1, 0][None, :], z_tris[:, 1, 1][None, :]
        x2, y2 = z_tris[:, 2, 0][None, :], z_tris[:, 2, 1][None, :]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok_d = np.abs(det) >= 1.0e-12
        sdet = np.where(ok_d, det, 1.0)
        pxf = px_flat[:, None]
        pyf = py_flat[:, None]
        u = ((y1 - y2) * (pxf - x2) + (x2 - x1) * (pyf - y2)) / sdet
        v = ((y2 - y0) * (pxf - x2) + (x0 - x2) * (pyf - y2)) / sdet
        w = 1.0 - u - v
        hit = ok_d & (u >= -1.0e-6) & (v >= -1.0e-6) & (w >= -1.0e-6)
        weight_grid = np.max(np.where(hit, z_wv[None, :], 0.0), axis=1)

        covered = weight_grid > 1.0e-6
        n_cov = int(np.count_nonzero(covered))
        if n_cov == 0:
            continue
        cell_area = dx * dy
        cov_x = px_flat[covered]
        cov_y = py_flat[covered]
        cov_w = weight_grid[covered]
        zone_sv = float(np.sum(cov_w)) * cell_area
        if zone_sv < 1.0e-7:
            continue
        sv_total += zone_sv
        # Compute AR-scaled lift-curve slope for this vertical zone (Helmbold low-AR formula)
        h_v = max(float(np.max(cov_y) - np.min(cov_y)) + dy, 1.0e-3)
        ar_v_raw = (h_v * h_v) / max(n_cov * cell_area, 1.0e-6)
        ar_v_eff = ar_v_raw * (1.6 if zone_name != "center" else 1.0)
        cl_alpha_zone = (2.0 * math.pi * ar_v_eff) / (2.0 + math.sqrt(4.0 + ar_v_eff * ar_v_eff))
        cl_alpha_zone = max(0.15, min(2.4, cl_alpha_zone))
        arm_x = cg_x - cov_x
        eta_cells = np.full_like(arm_x, 0.75) * cov_w
        moment_yaw_arm += cl_alpha_zone * float(np.sum(eta_cells * arm_x)) * cell_area
        moment_yaw_damp_arm += cl_alpha_zone * float(np.sum(eta_cells * (arm_x * arm_x))) * cell_area
        moment_roll_arm += cl_alpha_zone * float(np.sum(eta_cells * (cov_y - cg_y))) * cell_area
        cy_beta_accum += cl_alpha_zone * float(np.sum(eta_cells)) * cell_area

    cy_beta = float(np.clip(-(cy_beta_accum / s_ref) - 0.03, -1.2, -0.03))
    # +Y up right-handed frame: weathercock stability requires cn_beta < 0
    cn_beta = float(np.clip(-(moment_yaw_arm / (s_ref * b_ref)), -0.50, 0.20))
    dihedral_rad = math.radians(float(dihedral_deg))
    # Pure physical dihedral + vertical-surface roll moment (no hardcoded -0.10 bias)
    cl_beta = float(
        np.clip(
            -0.8 * max(dihedral_rad, -0.25) - 0.5 * (moment_roll_arm / (s_ref * b_ref)),
            -0.60,
            0.20,
        )
    )
    # Physical yaw damping from vertical surfaces: Cn_r = -2 * sum(cl_alpha_v * Sv * arm_x^2) / (S_ref * b_ref^2)
    cn_r_phys = -2.0 * (moment_yaw_damp_arm / max(s_ref * b_ref * b_ref, 1.0e-7))
    return cn_beta, cy_beta, cl_beta, float(cn_r_phys)


def estimate_lateral_derivatives_from_faces(
    faces: Sequence[object],
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_span_m: float,
    dihedral_deg: float = 0.0,
) -> Tuple[float, float, float]:
    """Derive (cn_beta, cy_beta, cl_beta) from vertical keel and winglet 3D surfaces."""
    cn_beta, cy_beta, cl_beta, _ = _estimate_lateral_derivatives_full(
        faces=faces, cg_m=cg_m, ref_area_m2=ref_area_m2, ref_span_m=ref_span_m, dihedral_deg=dihedral_deg
    )
    return cn_beta, cy_beta, cl_beta


def extract_vlm_panels_from_faces(
    faces: Sequence[object],
    elevon_deg: float = 0.0,
    n_span: int = 8,
    n_chord: int = 4,
    min_panel_area: float = 1.0e-5,
    elevon_chord_fraction: float = 0.20,
    _tri_cache: Optional[_TriCache] = None,
) -> List[VLMPanel]:
    """Sample folded 3D origami faces onto a structured spanwise-chordwise VLM lattice."""
    tris_all, n_vec_all, n_mag_all, z_mean_all, _ = (
        _tri_cache if _tri_cache is not None else _triangulate_faces(faces)
    )
    if tris_all.shape[0] == 0:
        return []

    keep_area = (0.5 * n_mag_all) >= min_panel_area
    if not np.any(keep_area):
        return []
    tris_k = tris_all[keep_area]
    norms_k = n_vec_all[keep_area] / n_mag_all[keep_area, None]
    z_mean_k = z_mean_all[keep_area]

    # Single geometric criterion (|n_z| > 0.42): low-angle winglets stay unified in lifting_tris
    # so co-planar winglet/tip faces never split into duplicate overlapping vortex sheets (ISS-201).
    steep_mask = (np.abs(z_mean_k) > 0.015) & (np.abs(norms_k[:, 2]) > 0.42)
    lift_mask = (~steep_mask) & (np.abs(norms_k[:, 1]) >= 0.25)
    if not np.any(lift_mask):
        return []

    tri_arr = tris_k[lift_mask]
    norm_arr = norms_k[lift_mask].copy()

    # Only normalize underside folded plies to +Y when the lifting sheet has genuine upward (+Y) faces.
    # If the entire input lifting mesh is explicitly inverted (all n_y < 0), preserve its -Y normal sign.
    if bool(np.any(norm_arr[:, 1] > 0.0)):
        neg_y = norm_arr[:, 1] < 0.0
        if np.any(neg_y):
            norm_arr[neg_y] = -norm_arr[neg_y]
    else:
        warnings.warn(
            "All lifting faces in VLM input have inverted (-Y) normals; preserving downward normal orientation.",
            UserWarning,
            stacklevel=2,
        )

    winglet_tris: dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"left": [], "right": []}
    if np.any(steep_mask):
        for idx_s in np.nonzero(steep_mask)[0]:
            normal = norms_k[idx_s].copy()
            z_tri_mean = float(z_mean_k[idx_s])
            if normal[1] < 0.0:
                normal = -normal
            side_key = "left" if z_tri_mean < 0.0 else "right"
            if abs(normal[1]) < 1.0e-3:
                target_z = -1.0 if side_key == "left" else 1.0
                if normal[2] * target_z < 0.0:
                    normal = -normal
            winglet_tris[side_key].append((tris_k[idx_s], normal))

    x_min, x_max = float(np.min(tri_arr[:, :, 0])), float(np.max(tri_arr[:, :, 0]))
    z_min, z_max = float(np.min(tri_arr[:, :, 2])), float(np.max(tri_arr[:, :, 2]))
    if (z_max - z_min) < 1e-3 or (x_max - x_min) < 1e-3:
        return []

    # Pre-pack triangle X-Z barycentric coefficients for vectorized (M, T) surface sampling
    tx0, tz0 = tri_arr[:, 0, 0], tri_arr[:, 0, 2]
    tx1, tz1 = tri_arr[:, 1, 0], tri_arr[:, 1, 2]
    tx2, tz2 = tri_arr[:, 2, 0], tri_arr[:, 2, 2]
    ty0, ty1, ty2 = tri_arr[:, 0, 1], tri_arr[:, 1, 1], tri_arr[:, 2, 1]
    dets = (tz1 - tz2) * (tx0 - tx2) + (tx2 - tx1) * (tz0 - tz2)
    valid_det = np.abs(dets) >= 1e-12
    safe_dets = np.where(valid_det, dets, 1.0)
    au = (tz1 - tz2) / safe_dets
    bu = (tx2 - tx1) / safe_dets
    av = (tz2 - tz0) / safe_dets
    bv = (tx0 - tx2) / safe_dets

    def sample_surface(px: float, pz: float) -> Optional[Tuple[float, np.ndarray]]:
        dx2 = px - tx2
        dz2 = pz - tz2
        u = au * dx2 + bu * dz2
        v = av * dx2 + bv * dz2
        w = 1.0 - u - v
        mask = valid_det & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if not np.any(mask):
            return None
        ys = u * ty0 + v * ty1 + w * ty2
        idxs = np.nonzero(mask)[0]
        best = idxs[int(np.argmax(ys[idxs]))]
        return float(ys[best]), norm_arr[best]

    def sample_surface_batch(px_arr: np.ndarray, pz_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx2 = px_arr[:, None] - tx2[None, :]
        dz2 = pz_arr[:, None] - tz2[None, :]
        u = au[None, :] * dx2 + bu[None, :] * dz2
        v = av[None, :] * dx2 + bv[None, :] * dz2
        w = 1.0 - u - v
        mask = valid_det[None, :] & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        has_hit = np.any(mask, axis=1)
        ys = np.where(mask, u * ty0[None, :] + v * ty1[None, :] + w * ty2[None, :], -np.inf)
        best_idx = np.argmax(ys, axis=1)
        best_y = ys[np.arange(px_arr.shape[0]), best_idx]
        best_n = norm_arr[best_idx]
        return has_hit, best_y, best_n

    elevon_rad = math.radians(float(elevon_deg))
    z_edges = np.linspace(z_min, z_max, n_span + 1)
    probe_xs = np.linspace(x_min, x_max, 81)

    # Pre-probe chord extents along shared spanwise stations z_edges so adjacent panels share
    # identical bound-vortex endpoints (preserving Helmholtz vortex-filament continuity).
    def _probe_chord_at_z(z_val: float) -> Optional[Tuple[float, float]]:
        px = probe_xs[:, None]
        u = ((tz1 - tz2)[None, :] * (px - tx2[None, :]) + (tx2 - tx1)[None, :] * (z_val - tz2[None, :])) / safe_dets[None, :]
        v = ((tz2 - tz0)[None, :] * (px - tx2[None, :]) + (tx0 - tx2)[None, :] * (z_val - tz2[None, :])) / safe_dets[None, :]
        w = 1.0 - u - v
        hit_any = np.any(valid_det[None, :] & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6), axis=1)
        hit_xs = probe_xs[hit_any]
        if hit_xs.size < 2:
            return None
        return float(hit_xs[-1]), float(hit_xs[0])  # (x_le, x_te)

    z_span = z_max - z_min
    edge_chords: List[Optional[Tuple[float, float]]] = []
    for j_e in range(n_span + 1):
        z_probe = float(z_edges[j_e])
        if j_e == 0:
            z_probe = z_min + 1.0e-3 * z_span
        elif j_e == n_span:
            z_probe = z_max - 1.0e-3 * z_span
        edge_chords.append(_probe_chord_at_z(z_probe))

    panels: List[VLMPanel] = []
    for j in range(n_span):
        za = float(z_edges[j])
        zb = float(z_edges[j + 1])
        zm = 0.5 * (za + zb)
        dz = zb - za

        mid_chord = _probe_chord_at_z(zm)
        eps_z = max(1.0e-3 * z_span, 0.10 * dz)
        if mid_chord is None or (mid_chord[0] - mid_chord[1]) < 8.0e-3 or abs(zm) < 0.25 * dz:
            c_neg = _probe_chord_at_z(zm - eps_z)
            c_pos = _probe_chord_at_z(zm + eps_z)
            candidates = [c for c in (mid_chord, c_neg, c_pos) if c is not None]
            if candidates:
                mid_chord = (max(c[0] for c in candidates), min(c[1] for c in candidates))
        if mid_chord is None:
            continue
        x_le_m, x_te_m = mid_chord
        strip_chord = x_le_m - x_te_m
        if strip_chord < 8.0e-3:
            continue

        # Share edge (x_le, x_te) with adjacent strips when valid; fall back to strip midpoint at tips
        ec_a = edge_chords[j]
        ec_b = edge_chords[j + 1]
        x_le_a, x_te_a = ec_a if ec_a is not None else (x_le_m, x_te_m)
        x_le_b, x_te_b = ec_b if ec_b is not None else (x_le_m, x_te_m)
        if (x_le_a - x_te_a) < 4.0e-3:
            x_le_a, x_te_a = x_le_m, x_te_m
        if (x_le_b - x_te_b) < 4.0e-3:
            x_le_b, x_te_b = x_le_m, x_te_m

        x_edges_a = np.linspace(x_le_a, x_te_a, n_chord + 1)
        x_edges_b = np.linspace(x_le_b, x_te_b, n_chord + 1)
        x_edges_m = 0.5 * (x_edges_a + x_edges_b)
        za_sample = z_min + 1.0e-3 * z_span if j == 0 else za
        zb_sample = z_max - 1.0e-3 * z_span if j == n_span - 1 else zb

        # Vectorized batch surface sampling for all 5 points x n_chord panels in this strip
        xf_m_arr = x_edges_m[:-1]
        xb_m_arr = x_edges_m[1:]
        dc_arr = xf_m_arr - xb_m_arr
        x_qca_arr = x_edges_a[:-1] - 0.25 * (x_edges_a[:-1] - x_edges_a[1:])
        x_qcb_arr = x_edges_b[:-1] - 0.25 * (x_edges_b[:-1] - x_edges_b[1:])
        x_tc_arr = xf_m_arr - 0.75 * dc_arr
        px_strip = np.concatenate([
            xf_m_arr - 0.25 * dc_arr,
            xf_m_arr - 0.50 * dc_arr,
            x_tc_arr,
            x_qca_arr,
            x_qcb_arr,
        ])
        pz_strip = np.concatenate([
            np.full(n_chord, zm),
            np.full(n_chord, zm),
            np.full(n_chord, zm),
            np.full(n_chord, za_sample),
            np.full(n_chord, zb_sample),
        ])
        s_hit, s_y, s_n = sample_surface_batch(px_strip, pz_strip)

        for ic in range(n_chord):
            dc = float(dc_arr[ic])
            if dc < 1.0e-4:
                continue
            xf = float(xf_m_arr[ic])
            x_qc_a = float(x_qca_arr[ic])
            x_qc_b = float(x_qcb_arr[ic])
            x_tc = float(x_tc_arr[ic])

            # 3-point chordwise anti-aliased surface sampling along strip midpoint
            valid_s: List[Tuple[float, np.ndarray]] = []
            for k_pt in (ic, n_chord + ic, 2 * n_chord + ic):
                if s_hit[k_pt]:
                    valid_s.append((float(s_y[k_pt]), s_n[k_pt]))
            if not valid_s:
                eps_z_s = max(1.0e-3 * z_span, 0.10 * dz)
                for z_alt in (zm - eps_z_s, zm + eps_z_s):
                    for x_alt in (xf - 0.25 * dc, xf - 0.50 * dc, x_tc):
                        s_alt = sample_surface(x_alt, z_alt)
                        if s_alt is not None:
                            valid_s.append(s_alt)
            if not valid_s:
                continue
            yc = float(valid_s[-1][0])
            n_avg = np.mean(np.stack([s[1] for s in valid_s], axis=0), axis=0)
            n_norm = float(np.linalg.norm(n_avg))
            if n_norm < 1.0e-9:
                continue
            normal = (n_avg / n_norm).copy()

            # Sample shared spanwise vertices only when normal matches the strip plane
            # so steep folds/winglets cannot lift bound_a/bound_b away from collocation.
            ia_idx = 3 * n_chord + ic
            ib_idx = 4 * n_chord + ic
            sa_pt = (float(s_y[ia_idx]), s_n[ia_idx]) if s_hit[ia_idx] else None
            sb_pt = (float(s_y[ib_idx]), s_n[ib_idx]) if s_hit[ib_idx] else None
            ny_safe = max(abs(float(normal[1])), 0.50)
            dy_dz = -float(normal[2]) / ny_safe
            dy_dx = -float(normal[0]) / ny_safe
            ya = (
                float(sa_pt[0])
                if (sa_pt is not None and float(np.dot(sa_pt[1], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_a - x_tc) + dy_dz * (za - zm))
            )
            yb = (
                float(sb_pt[0])
                if (sb_pt is not None and float(np.dot(sb_pt[1], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_b - x_tc) + dy_dz * (zb - zm))
            )

            # True surface strip area dc * dz / |n_y| computed before elevon normal deflection
            area = dc * dz / ny_safe
            c_lo = float(ic) / float(n_chord)
            c_hi = float(ic + 1) / float(n_chord)
            el_start = 1.0 - max(0.05, min(0.50, float(elevon_chord_fraction)))
            el_overlap = max(0.0, min(c_hi, 1.0) - max(c_lo, el_start)) / max(c_hi - c_lo, 1.0e-9)
            if abs(elevon_rad) > 1e-6 and el_overlap > 1e-6:
                eff_el = elevon_rad * el_overlap
                ca = math.cos(eff_el)
                sa = math.sin(eff_el)
                nx = normal[0] * ca + normal[1] * sa
                ny = -normal[0] * sa + normal[1] * ca
                normal = np.array([nx, ny, normal[2]], dtype=float)
                normal = normal / max(float(np.linalg.norm(normal)), 1e-9)

            bound_a = np.array([x_qc_a, ya, za], dtype=float)
            bound_b = np.array([x_qc_b, yb, zb], dtype=float)
            colloc = np.array([x_tc, yc, zm], dtype=float)

            panels.append(
                VLMPanel(
                    bound_a=bound_a,
                    bound_b=bound_b,
                    collocation=colloc,
                    normal=normal,
                    area=area,
                    chord=dc,
                )
            )

    # Non-planar 3D winglet panels parameterized along true local span (no 75.5 deg normal cliff)
    for side_key, wtris in winglet_tris.items():
        if not wtris:
            continue
        w_pts = np.vstack([t for t, _ in wtris])
        w_norms = np.stack([n for _, n in wtris], axis=0)
        w_areas = np.array([0.5 * float(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0]))) for t, _ in wtris], dtype=float)
        n_mean = np.sum(w_norms * w_areas[:, None], axis=0)
        n_mag = float(np.linalg.norm(n_mean))
        if n_mag < 1.0e-9:
            continue
        w_norm = n_mean / n_mag
        # Local winglet span unit vector orthogonal to +X and w_norm, pointing from wingtip outward/upward
        s_vec = np.cross(np.array([1.0, 0.0, 0.0], dtype=float), w_norm)
        s_mag = float(np.linalg.norm(s_vec))
        if s_mag < 1.0e-6:
            continue
        s_hat = s_vec / s_mag
        # Orient bound_a -> bound_b consistently along +Z (left: tip -> root, right: root -> tip)
        if side_key == "left":
            if s_hat[2] < 0.0 and s_hat[1] > 0.0:
                pass
            if float(np.dot(s_hat, np.array([0.0, -1.0, 1.0]))) < 0.0:
                s_hat = -s_hat
        else:
            if float(np.dot(s_hat, np.array([0.0, 1.0, 1.0]))) < 0.0:
                s_hat = -s_hat
        s_coords = w_pts @ s_hat
        s_lo, s_hi = float(np.min(s_coords)), float(np.max(s_coords))
        s_len = s_hi - s_lo
        if s_len < 3.0e-3:
            continue
        origin = 0.5 * (np.min(w_pts, axis=0) + np.max(w_pts, axis=0))
        p_a_base = origin + (s_lo - float(np.dot(origin, s_hat))) * s_hat
        p_b_base = origin + (s_hi - float(np.dot(origin, s_hat))) * s_hat

        # Sample true swept leading/trailing x-extents at s_lo and s_hi (avoids phantom rectangular forward area)
        def _winglet_x_bounds(s_target: float) -> Optional[Tuple[float, float]]:
            xs_hit: List[float] = []
            for tri, _ in wtris:
                sv = tri @ s_hat
                for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                    d0, d1 = float(sv[e0] - s_target), float(sv[e1] - s_target)
                    if abs(d0) <= 1.0e-6:
                        xs_hit.append(float(tri[e0, 0]))
                    if (d0 < 0.0 and d1 > 0.0) or (d0 > 0.0 and d1 < 0.0):
                        t_e = d0 / (d0 - d1)
                        xs_hit.append(float(tri[e0, 0] + t_e * (tri[e1, 0] - tri[e0, 0])))
            if len(xs_hit) < 2:
                return None
            return max(xs_hit), min(xs_hit)

        wl_xb_a = _winglet_x_bounds(s_lo + 0.05 * s_len)
        wl_xb_b = _winglet_x_bounds(s_hi - 0.05 * s_len)
        wl_xb_m = _winglet_x_bounds(0.5 * (s_lo + s_hi))
        if wl_xb_m is None:
            continue
        x_le_a, x_te_a = wl_xb_a if wl_xb_a is not None else wl_xb_m
        x_le_b, x_te_b = wl_xb_b if wl_xb_b is not None else wl_xb_m
        if 0.5 * ((x_le_a - x_te_a) + (x_le_b - x_te_b)) < 8.0e-3:
            continue
        # Ensure normal obeys right-hand rule with bound_b - bound_a so positive gamma gives consistent Trefftz sign
        if float(np.dot(np.cross(np.array([-1.0, 0.0, 0.0]), s_hat), w_norm)) < 0.0:
            w_norm = -w_norm
        x_edges_wa = np.linspace(x_le_a, x_te_a, n_chord + 1)
        x_edges_wb = np.linspace(x_le_b, x_te_b, n_chord + 1)
        x_edges_wm = 0.5 * (x_edges_wa + x_edges_wb)
        for ic in range(n_chord):
            xf_wa, xb_wa = float(x_edges_wa[ic]), float(x_edges_wa[ic + 1])
            xf_wb, xb_wb = float(x_edges_wb[ic]), float(x_edges_wb[ic + 1])
            xf_wm, xb_wm = float(x_edges_wm[ic]), float(x_edges_wm[ic + 1])
            dc_w = xf_wm - xb_wm
            if dc_w < 1.0e-4:
                continue
            x_qc_wa = xf_wa - 0.25 * (xf_wa - xb_wa)
            x_qc_wb = xf_wb - 0.25 * (xf_wb - xb_wb)
            x_tc_w = xf_wm - 0.75 * dc_w
            ba = np.array([x_qc_wa, p_a_base[1], p_a_base[2]], dtype=float)
            bb = np.array([x_qc_wb, p_b_base[1], p_b_base[2]], dtype=float)
            cc = np.array([x_tc_w, 0.5 * (p_a_base[1] + p_b_base[1]), 0.5 * (p_a_base[2] + p_b_base[2])], dtype=float)
            panels.append(
                VLMPanel(
                    bound_a=ba,
                    bound_b=bb,
                    collocation=cc,
                    normal=w_norm.copy(),
                    area=dc_w * s_len,
                    chord=dc_w,
                )
            )

    return panels


class VLMSolver:
    """Vectorized 3D Horseshoe VLM solver supporting NumPy (CPU) and CuPy (CUDA GPU)."""

    def __init__(
        self,
        air_density: float = 1.225,
        kinematic_viscosity: float = 1.5e-5,
        core_eps: float = 1.0e-2,
        tikhonov_reg: float = 1.0e-4,
        device: str = "auto",
        calibration: Optional[CFDCalibrationProfile] = None,
    ) -> None:
        self.rho = float(air_density)
        self.nu = float(kinematic_viscosity)
        self.core_eps = float(core_eps)  # Dimensionless fraction of median panel span
        self.tikhonov_reg = float(tikhonov_reg)
        self.backend: ComputeBackend = resolve_backend(device)
        self.calibration: CFDCalibrationProfile = calibration or load_calibration_profile()

    def _effective_core_eps(self, a: np.ndarray, b: np.ndarray) -> float:
        """Scale-invariant vortex core radius proportional to median panel bound-vortex span."""
        seg_lens = np.linalg.norm(b - a, axis=-1)
        pos = seg_lens[seg_lens > 0.0]
        ref_len = float(np.median(pos)) if pos.size > 0 else 1.0
        return self.core_eps * ref_len

    def _trailing_wake_tensor_xp(
        self,
        pts: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        wake_dir: Tuple[float, float, float] = (-1.0, 0.0, 0.0),
        eps: Optional[float] = None,
    ):
        """On-device vectorized (M, N, 3) trailing-vortex induced velocity tensor."""
        xp = self.backend.xp
        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]  # (M, 1, 3)
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        eps_val = self._effective_core_eps(a, b) if eps is None else float(eps)
        eps2 = eps_val * eps_val
        inv_4pi = 1.0 / (4.0 * math.pi)
        is_neg_x = (wake_dir[0] == -1.0 and wake_dir[1] == 0.0 and wake_dir[2] == 0.0)
        if not is_neg_x:
            w_arr = np.asarray(wake_dir, dtype=float)
            w_norm = max(float(np.linalg.norm(w_arr)), 1.0e-12)
            wx, wy, wz = float(w_arr[0] / w_norm), float(w_arr[1] / w_norm), float(w_arr[2] / w_norm)

        def _semi_inf(origin):
            rx = P[:, :, 0] - origin[:, :, 0]
            ry = P[:, :, 1] - origin[:, :, 1]
            rz = P[:, :, 2] - origin[:, :, 2]
            r_norm = xp.sqrt(rx * rx + ry * ry + rz * rz + eps2)
            if is_neg_x:
                denom = r_norm * (r_norm + rx) + eps2
                scale = inv_4pi / denom
                return xp.stack([xp.zeros_like(rx), rz * scale, -ry * scale], axis=-1)
            dot_wr = wx * rx + wy * ry + wz * rz
            denom = r_norm * (r_norm - dot_wr) + eps2
            scale = inv_4pi / denom
            return xp.stack(
                [(wy * rz - wz * ry) * scale, (wz * rx - wx * rz) * scale, (wx * ry - wy * rx) * scale],
                axis=-1,
            )

        return _semi_inf(B) - _semi_inf(A)

    def _trailing_wake_tensor(
        self,
        pts: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        wake_dir: Tuple[float, float, float] = (-1.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Vectorized (M, N, 3) trailing-vortex induced velocity tensor on active backend."""
        return self.backend.to_numpy(self._trailing_wake_tensor_xp(pts, a, b, wake_dir=wake_dir))

    def _bound_vortex_tensor_xp(
        self,
        pts: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        zero_diag: bool = False,
        eps: Optional[float] = None,
    ):
        """On-device vectorized (M, N, 3) finite bound-vortex induced velocity tensor."""
        xp = self.backend.xp
        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]
        eps_val = self._effective_core_eps(a, b) if eps is None else float(eps)
        eps2 = eps_val * eps_val

        r1x, r1y, r1z = P[:, :, 0] - A[:, :, 0], P[:, :, 1] - A[:, :, 1], P[:, :, 2] - A[:, :, 2]
        r2x, r2y, r2z = P[:, :, 0] - B[:, :, 0], P[:, :, 1] - B[:, :, 1], P[:, :, 2] - B[:, :, 2]
        r0x, r0y, r0z = B[:, :, 0] - A[:, :, 0], B[:, :, 1] - A[:, :, 1], B[:, :, 2] - A[:, :, 2]
        cx = r1y * r2z - r1z * r2y
        cy = r1z * r2x - r1x * r2z
        cz = r1x * r2y - r1y * r2x
        r0_sq = r0x * r0x + r0y * r0y + r0z * r0z
        cross_sq = cx * cx + cy * cy + cz * cz + eps2 * r0_sq
        n1 = xp.sqrt(r1x * r1x + r1y * r1y + r1z * r1z + eps2)
        n2 = xp.sqrt(r2x * r2x + r2y * r2y + r2z * r2z + eps2)
        dot_term = (r0x * r1x + r0y * r1y + r0z * r1z) / n1 - (r0x * r2x + r0y * r2y + r0z * r2z) / n2
        fac = dot_term / (4.0 * math.pi * cross_sq)
        v_bound = xp.stack([cx * fac, cy * fac, cz * fac], axis=-1)
        if zero_diag and pts.shape[0] == a.shape[0]:
            eye_mask = xp.eye(pts.shape[0], dtype=bool)[:, :, None]
            v_bound = xp.where(eye_mask, 0.0, v_bound)
        return v_bound

    def _bound_vortex_tensor(self, pts: np.ndarray, a: np.ndarray, b: np.ndarray, zero_diag: bool = False) -> np.ndarray:
        """Vectorized (M, N, 3) finite bound-vortex induced velocity tensor (Biot-Savart)."""
        return self.backend.to_numpy(self._bound_vortex_tensor_xp(pts, a, b, zero_diag=zero_diag))

    def _build_aic(
        self,
        panels: Sequence[VLMPanel],
        wake_dir: Tuple[float, float, float] = (-1.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Vectorized Aerodynamic Influence Coefficient matrix A_ij = V_ind(j -> i) . n_i (zero Host<->Device round-trips)."""
        xp = self.backend.xp
        n = len(panels)
        pts = np.stack([p.collocation for p in panels], axis=0)
        norms = np.stack([p.normal for p in panels], axis=0)
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)

        v_bound = self._bound_vortex_tensor_xp(pts, a, b, zero_diag=False)
        v_wake = self._trailing_wake_tensor_xp(pts, a, b, wake_dir=wake_dir)
        N_vec = xp.asarray(norms, dtype=xp.float64)[:, None, :]
        aic = xp.sum((v_bound + v_wake) * N_vec, axis=-1)
        diag_scale = xp.maximum(xp.mean(xp.abs(xp.diag(aic))), 1.0e-12)
        aic = aic - xp.eye(n, dtype=xp.float64) * (self.tikhonov_reg * diag_scale)
        return self.backend.to_numpy(aic)

    def _build_wake_matrix(
        self,
        panels: Sequence[VLMPanel],
        wake_dir: Tuple[float, float, float] = (-1.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Vectorized (N, N, 3) trailing + mutual bound-vortex velocity influence at bound midpoints."""
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        mids = 0.5 * (a + b)
        return (
            self._trailing_wake_tensor(mids, a, b, wake_dir=wake_dir)
            + self._bound_vortex_tensor(mids, a, b, zero_diag=True)
        )

    def solve_alpha(
        self,
        panels: Sequence[VLMPanel],
        aic: Optional[np.ndarray],
        alpha_deg: float,
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: Optional[float] = None,
        wake_mat: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Solve panel circulations at a single alpha with body-axis (-X) trailing wake and mutual bound induction."""
        alpha = math.radians(float(alpha_deg))
        wake_dir = (-1.0, 0.0, 0.0)
        v_inf = np.array([-speed_mps * math.cos(alpha), speed_mps * math.sin(alpha), 0.0], dtype=float)

        aic_eff = aic if aic is not None else self._build_aic(panels, wake_dir=wake_dir)
        norms = np.stack([p.normal for p in panels], axis=0)
        rhs = -(norms @ v_inf)
        try:
            gamma = np.linalg.solve(aic_eff, rhs)
        except np.linalg.LinAlgError:
            gamma, *_ = np.linalg.lstsq(aic_eff, rhs, rcond=None)

        if wake_mat is None:
            wake_mat = self._build_wake_matrix(panels, wake_dir=wake_dir)

        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        l_vecs = b - a
        mids = 0.5 * (a + b)
        cg = np.asarray(cg_m, dtype=float)

        v_ind_all = np.einsum("ijk,j->ik", wake_mat, gamma)
        v_eff = v_inf[None, :] + v_ind_all
        f_panels = (self.rho * gamma)[:, None] * np.cross(v_eff, l_vecs)
        total_force = np.sum(f_panels, axis=0)
        total_moment = np.sum(np.cross(mids - cg[None, :], f_panels), axis=0)

        lift_dir = np.array([math.sin(alpha), math.cos(alpha), 0.0], dtype=float)
        drag_dir = np.array([-math.cos(alpha), math.sin(alpha), 0.0], dtype=float)

        q_dyn = 0.5 * self.rho * speed_mps * speed_mps
        s_ref = max(float(ref_area_m2), 1e-12)
        c_ref = max(float(ref_chord_m), 1e-9)
        span_eff = float(ref_span_m) if ref_span_m is not None else max(float(np.max(b[:, 2]) - np.min(a[:, 2])), 1e-9)
        b_ref = max(span_eff, 1e-9)

        cl = float(np.dot(total_force, lift_dir)) / (q_dyn * s_ref)
        ar_eff = max((b_ref * b_ref) / s_ref, 0.2)

        # Far-field Trefftz-plane induced drag (strictly positive-definite, captures spanwise loading & winglet efficiency)
        # Project bound-vortex endpoints onto the Y-Z Trefftz plane orthogonal to wake_dir=(-1,0,0)
        # so chordwise panels on a planar wing share the same wake sheet without spurious c*sin(alpha) stagger
        a_e1 = a[:, 1]
        a_e2 = a[:, 2]
        b_e1 = b[:, 1]
        b_e2 = b[:, 2]
        ds_e1 = b_e1 - a_e1
        ds_e2 = b_e2 - a_e2
        # 2-point Gauss-Legendre quadrature on each Trefftz-plane panel [a_i, b_i]
        # Eliminates coarse-grid midpoint self-induction underestimation (which violated Munk's e <= 1 bound)
        eps_t2 = (0.25 * self._effective_core_eps(a, b)) ** 2
        gl_offset = 0.5 / math.sqrt(3.0)
        flux_t = np.zeros(len(panels), dtype=float)
        for xi in (0.5 - gl_offset, 0.5 + gl_offset):
            q_e1 = a_e1 + xi * ds_e1
            q_e2 = a_e2 + xi * ds_e2
            d_b1 = q_e1[:, None] - b_e1[None, :]
            d_b2 = q_e2[:, None] - b_e2[None, :]
            r_b2 = d_b1 * d_b1 + d_b2 * d_b2 + eps_t2
            d_a1 = q_e1[:, None] - a_e1[None, :]
            d_a2 = q_e2[:, None] - a_e2[None, :]
            r_a2 = d_a1 * d_a1 + d_a2 * d_a2 + eps_t2
            vt_e1 = ((d_b2 / r_b2) - (d_a2 / r_a2)) @ gamma / (2.0 * math.pi)
            vt_e2 = ((-d_b1 / r_b2) + (d_a1 / r_a2)) @ gamma / (2.0 * math.pi)
            flux_t += 0.5 * (vt_e1 * ds_e2 - vt_e2 * ds_e1)
        # D_i = -0.5 * rho * sum(gamma_i * integral(v_T . n_T ds))
        trefftz_drag_n = -0.5 * self.rho * float(np.sum(gamma * flux_t))
        cdi_trefftz = trefftz_drag_n / (q_dyn * s_ref)
        if math.isfinite(cdi_trefftz) and cdi_trefftz > 0.0:
            cdi = cdi_trefftz
        else:
            drag_raw = float(np.dot(total_force, drag_dir)) / (q_dyn * s_ref)
            cdi = max(drag_raw, (cl * cl) / (math.pi * ar_eff), 0.0)

        cl_roll = float(total_moment[0]) / (q_dyn * s_ref * b_ref)
        cn_yaw = float(total_moment[1]) / (q_dyn * s_ref * b_ref)
        cm = float(total_moment[2]) / (q_dyn * s_ref * c_ref)
        return float(cl), float(cdi), float(cm), float(cl_roll), float(cn_yaw)

    def _solve_alphas_batch(
        self,
        panels: Sequence[VLMPanel],
        aic: np.ndarray,
        alphas_deg: Sequence[float],
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: Optional[float],
        wake_mat: np.ndarray,
        eps: Optional[float] = None,
    ) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
        """Solve all angles of attack in a single LU solve + single Trefftz quadrature matrix."""
        n_p = len(panels)
        alphas_rad = np.radians(np.asarray(alphas_deg, dtype=np.float64))
        n_a = alphas_rad.shape[0]
        ca_a = np.cos(alphas_rad)
        sa_a = np.sin(alphas_rad)
        v_infs = np.stack([-speed_mps * ca_a, speed_mps * sa_a, np.zeros(n_a, dtype=np.float64)], axis=-1)  # (A, 3)

        norms = np.stack([p.normal for p in panels], axis=0)  # (N, 3)
        rhs = -(norms @ v_infs.T)  # (N, A)
        try:
            gammas = np.linalg.solve(aic, rhs)  # (N, A)
        except np.linalg.LinAlgError:
            gammas, *_ = np.linalg.lstsq(aic, rhs, rcond=None)

        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        l_vecs = b - a
        mids = 0.5 * (a + b)
        cg = np.asarray(cg_m, dtype=np.float64)
        r_arm = mids - cg[None, :]  # (N, 3)

        # (A, N, 3) induced velocities at bound midpoints
        v_ind_all = np.einsum("ijk,ja->aik", wake_mat, gammas)
        v_eff = v_infs[:, None, :] + v_ind_all  # (A, N, 3)
        # Explicit 3-component cross product v_eff x l_vecs
        vx, vy, vz = v_eff[:, :, 0], v_eff[:, :, 1], v_eff[:, :, 2]
        lx, ly, lz = l_vecs[None, :, 0], l_vecs[None, :, 1], l_vecs[None, :, 2]
        scale_g = self.rho * gammas.T  # (A, N)
        fx = scale_g * (vy * lz - vz * ly)
        fy = scale_g * (vz * lx - vx * lz)
        fz = scale_g * (vx * ly - vy * lx)
        total_force = np.stack([np.sum(fx, axis=1), np.sum(fy, axis=1), np.sum(fz, axis=1)], axis=-1)  # (A, 3)

        rx, ry, rz = r_arm[None, :, 0], r_arm[None, :, 1], r_arm[None, :, 2]
        mx = np.sum(ry * fz - rz * fy, axis=1)
        my = np.sum(rz * fx - rx * fz, axis=1)
        mz = np.sum(rx * fy - ry * fx, axis=1)

        q_dyn = 0.5 * self.rho * speed_mps * speed_mps
        s_ref = max(float(ref_area_m2), 1e-12)
        c_ref = max(float(ref_chord_m), 1e-9)
        span_eff = float(ref_span_m) if ref_span_m is not None else max(float(np.max(b[:, 2]) - np.min(a[:, 2])), 1e-9)
        b_ref = max(span_eff, 1e-9)
        qs = q_dyn * s_ref
        ar_eff = max((b_ref * b_ref) / s_ref, 0.2)

        cl_arr = (total_force[:, 0] * sa_a + total_force[:, 1] * ca_a) / qs
        drag_raw_arr = (-total_force[:, 0] * ca_a + total_force[:, 1] * sa_a) / qs

        # Build angle-independent 2-point Gauss-Legendre Trefftz matrix ONCE for all alphas
        a_e1, a_e2 = a[:, 1], a[:, 2]
        b_e1, b_e2 = b[:, 1], b[:, 2]
        ds_e1, ds_e2 = b_e1 - a_e1, b_e2 - a_e2
        eps_val = self._effective_core_eps(a, b) if eps is None else float(eps)
        eps_t2 = (0.25 * eps_val) ** 2
        gl_offset = 0.5 / math.sqrt(3.0)
        inv_2pi = 1.0 / (2.0 * math.pi)
        t_mat = np.zeros((n_p, n_p), dtype=np.float64)
        for xi in (0.5 - gl_offset, 0.5 + gl_offset):
            q_e1 = a_e1 + xi * ds_e1
            q_e2 = a_e2 + xi * ds_e2
            d_b1 = q_e1[:, None] - b_e1[None, :]
            d_b2 = q_e2[:, None] - b_e2[None, :]
            r_b2 = d_b1 * d_b1 + d_b2 * d_b2 + eps_t2
            d_a1 = q_e1[:, None] - a_e1[None, :]
            d_a2 = q_e2[:, None] - a_e2[None, :]
            r_a2 = d_a1 * d_a1 + d_a2 * d_a2 + eps_t2
            k1 = ((d_b2 / r_b2) - (d_a2 / r_a2)) * inv_2pi
            k2 = ((-d_b1 / r_b2) + (d_a1 / r_a2)) * inv_2pi
            t_mat += 0.5 * (ds_e2[:, None] * k1 - ds_e1[:, None] * k2)
        flux_all = t_mat @ gammas  # (N, A)
        cdi_trefftz_arr = (-0.5 * self.rho * np.sum(gammas * flux_all, axis=0)) / qs

        cls: List[float] = []
        cdis: List[float] = []
        cms: List[float] = []
        rolls: List[float] = []
        yaws: List[float] = []
        for idx_a in range(n_a):
            cl_v = float(cl_arr[idx_a])
            cdi_t = float(cdi_trefftz_arr[idx_a])
            if math.isfinite(cdi_t) and cdi_t > 0.0:
                cdi_v = cdi_t
            else:
                cdi_v = max(float(drag_raw_arr[idx_a]), (cl_v * cl_v) / (math.pi * ar_eff), 0.0)
            cls.append(cl_v)
            cdis.append(cdi_v)
            cms.append(float(mz[idx_a]) / (qs * c_ref))
            rolls.append(float(mx[idx_a]) / (qs * b_ref))
            yaws.append(float(my[idx_a]) / (qs * b_ref))
        return cls, cdis, cms, rolls, yaws

    @staticmethod
    def _invalid_polar(
        ref_area_m2: float = 1.0e-4,
        ref_chord_m: float = 1.0e-3,
        ref_span_m: float = 1.0e-3,
        dihedral_deg: float = 0.0,
        elevon_deg: float = 0.0,
        panel_count: int = 0,
        cd0: float = 0.4,
    ) -> VLMPolar:
        s_ref = max(float(ref_area_m2), 1.0e-4) if math.isfinite(float(ref_area_m2)) else 1.0e-4
        c_ref = max(float(ref_chord_m), 1.0e-3) if math.isfinite(float(ref_chord_m)) else 1.0e-3
        b_ref = max(float(ref_span_m), 1.0e-3) if math.isfinite(float(ref_span_m)) else 1.0e-3
        dih = float(dihedral_deg) if math.isfinite(float(dihedral_deg)) else 0.0
        elv = float(elevon_deg) if math.isfinite(float(elevon_deg)) else 0.0
        cd0_safe = max(float(cd0), 0.4) if math.isfinite(float(cd0)) else 0.4
        return VLMPolar(
            cl0=0.0,
            cl_alpha=0.0,
            cm0=0.0,
            cm_alpha=0.0,
            cd0=cd0_safe,
            induced_k=1.0,
            cl_max=0.0,
            stall_alpha_deg=10.0,
            panel_count=int(panel_count),
            ref_area_m2=s_ref,
            ref_chord_m=c_ref,
            ref_span_m=b_ref,
            static_margin_norm=0.0,
            dihedral_deg=dih,
            elevon_deg=elv,
            ref_speed_mps=8.0,
            valid=False,
        )

    @staticmethod
    def polar_is_finite(polar: VLMPolar) -> bool:
        vals = (
            polar.cl0,
            polar.cl_alpha,
            polar.cm0,
            polar.cm_alpha,
            polar.cd0,
            polar.induced_k,
            polar.cl_max,
            polar.stall_alpha_deg,
            polar.ref_area_m2,
            polar.ref_chord_m,
            polar.ref_span_m,
            polar.ref_speed_mps,
            polar.cl_roll0,
            polar.cn_yaw0,
            polar.cn_beta,
            polar.cy_beta,
            polar.cm_q,
            polar.cl_p,
            polar.cn_r,
        )
        if not all(math.isfinite(float(v)) for v in vals):
            return False
        if polar.cl_beta is not None and not math.isfinite(float(polar.cl_beta)):
            return False
        return float(polar.ref_speed_mps) > 0.0

    def rescale_polar_for_speed(
        self,
        base_polar: VLMPolar,
        speed_mps: float,
        wet_ratio: float,
        layer_count: int = 4,
        nose_thickness_m: float = 0.0,
        cn_r_phys: Optional[float] = None,
    ) -> VLMPolar:
        """Exact O(1) speed rescaling of a speed-invariant inviscid VLMPolar (updates only cd0, cn_r, ref_speed_mps)."""
        spd = float(speed_mps)
        wr = float(wet_ratio)
        nt = float(nose_thickness_m)
        if not (
            math.isfinite(spd)
            and spd > 0.0
            and math.isfinite(wr)
            and wr >= 0.0
            and math.isfinite(nt)
            and (cn_r_phys is None or math.isfinite(float(cn_r_phys)))
        ):
            return self._invalid_polar(
                ref_area_m2=base_polar.ref_area_m2,
                ref_chord_m=base_polar.ref_chord_m,
                ref_span_m=base_polar.ref_span_m,
                dihedral_deg=base_polar.dihedral_deg,
                elevon_deg=base_polar.elevon_deg,
                panel_count=base_polar.panel_count,
            )
        if not base_polar.valid or not self.polar_is_finite(base_polar):
            return self._invalid_polar(
                ref_area_m2=base_polar.ref_area_m2,
                ref_chord_m=base_polar.ref_chord_m,
                ref_span_m=base_polar.ref_span_m,
                dihedral_deg=base_polar.dihedral_deg,
                elevon_deg=base_polar.elevon_deg,
                panel_count=base_polar.panel_count,
            )
        cal = self.calibration
        c_ref = max(float(base_polar.ref_chord_m), 1.0e-3)
        re = max(spd * c_ref / self.nu, 1.0e3)
        cf_lam = 1.328 / math.sqrt(re)
        re_ratio = max(cal.cd0_re_ref / re, 0.25) ** cal.cd0_re_exp
        cd0_thick = 0.20 * max(0.0, (nt - 0.0020) / c_ref)
        cd0_form = cal.cd0_form_offset * re_ratio + cal.cd0_layer_drag * max(0, int(layer_count) - 2) + cd0_thick
        cd0_new = max(2.0 * cf_lam * wr + cd0_form, 0.008)
        if cn_r_phys is not None:
            cn_r_new = float(
                np.clip(
                    float(cn_r_phys) * (abs(cal.cn_r_base) / 0.22) - 0.02 * (float(cd0_new) / 0.025),
                    -0.50,
                    -0.015,
                )
            )
        else:
            cn_r_new = float(
                np.clip(
                    float(base_polar.cn_r) - 0.02 * ((float(cd0_new) - float(base_polar.cd0)) / 0.025),
                    -0.50,
                    -0.015,
                )
            )
        return replace(base_polar, cd0=float(cd0_new), cn_r=cn_r_new, ref_speed_mps=float(speed_mps))

    @staticmethod
    def _vertical_wetted_area(faces: Sequence[object], _tri_cache: Optional[_TriCache] = None) -> float:
        """Deduplicated vertical keel/non-lifting surface projected area per span zone (SSOT with CFD calibration)."""
        tris, n_vec, n_mag, z_mean, is_wl = _tri_cache if _tri_cache is not None else _triangulate_faces(faces)
        if tris.shape[0] == 0:
            return 0.0
        ok_m = (~is_wl) & (n_mag > 1.0e-10)
        safe_mag = np.where(ok_m, n_mag, 1.0)
        center_mask = ok_m & (np.abs(n_vec[:, 1] / safe_mag) < 0.25) & (np.abs(z_mean) <= 0.015)
        vert_wetted = 0.0
        for _tarr in ([tris[center_mask]] if np.any(center_mask) else []):
            _xlo, _xhi = float(np.min(_tarr[:, :, 0])), float(np.max(_tarr[:, :, 0]))
            _ylo, _yhi = float(np.min(_tarr[:, :, 1])), float(np.max(_tarr[:, :, 1]))
            if (_xhi - _xlo) < 1.0e-4 or (_yhi - _ylo) < 1.0e-4:
                continue
            _nx_g, _ny_g = 24, 16
            _gx = np.linspace(_xlo, _xhi, _nx_g, endpoint=False) + 0.5 * (_xhi - _xlo) / _nx_g
            _gy = np.linspace(_ylo, _yhi, _ny_g, endpoint=False) + 0.5 * (_yhi - _ylo) / _ny_g
            _px, _py = np.meshgrid(_gx, _gy)
            _pxf, _pyf = _px.ravel()[:, None], _py.ravel()[:, None]
            _x0, _y0 = _tarr[:, 0, 0][None, :], _tarr[:, 0, 1][None, :]
            _x1, _y1 = _tarr[:, 1, 0][None, :], _tarr[:, 1, 1][None, :]
            _x2, _y2 = _tarr[:, 2, 0][None, :], _tarr[:, 2, 1][None, :]
            _det = (_y1 - _y2) * (_x0 - _x2) + (_x2 - _x1) * (_y0 - _y2)
            _ok = np.abs(_det) >= 1.0e-12
            _sdet = np.where(_ok, _det, 1.0)
            _u = ((_y1 - _y2) * (_pxf - _x2) + (_x2 - _x1) * (_pyf - _y2)) / _sdet
            _v = ((_y2 - _y0) * (_pxf - _x2) + (_x0 - _x2) * (_pyf - _y2)) / _sdet
            _w = 1.0 - _u - _v
            _cov = np.any(_ok & (_u >= -1e-6) & (_v >= -1e-6) & (_w >= -1e-6), axis=1)
            vert_wetted += float(np.sum(_cov)) * ((_xhi - _xlo) / _nx_g) * ((_yhi - _ylo) / _ny_g)
        return float(vert_wetted)

    def evaluate_mesh(
        self,
        faces: Sequence[object],
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: float,
        speed_mps: float = 8.0,
        elevon_deg: float = 0.0,
        dihedral_deg: float = 0.0,
        n_span: int = 8,
        n_chord: int = 4,
        layer_count: int = 4,
        nose_thickness_m: float = 0.0,
    ) -> VLMPolar:
        """Compute a complete aerodynamic polar directly from folded 3D origami faces."""
        spd = float(speed_mps)
        raw_s = float(ref_area_m2)
        raw_c = float(ref_chord_m)
        raw_b = float(ref_span_m)
        raw_dih = float(dihedral_deg)
        raw_elv = float(elevon_deg)
        raw_nt = float(nose_thickness_m)
        cg_valid = (
            len(cg_m) == 3
            and all(math.isfinite(float(v)) for v in cg_m)
        )
        if not (
            math.isfinite(spd)
            and spd > 0.0
            and math.isfinite(raw_s)
            and raw_s > 0.0
            and math.isfinite(raw_c)
            and raw_c > 0.0
            and math.isfinite(raw_b)
            and raw_b > 0.0
            and math.isfinite(raw_dih)
            and math.isfinite(raw_elv)
            and math.isfinite(raw_nt)
            and cg_valid
        ):
            self._last_speed_invariants = None
            return self._invalid_polar(
                ref_area_m2=raw_s,
                ref_chord_m=raw_c,
                ref_span_m=raw_b,
                dihedral_deg=raw_dih,
                elevon_deg=raw_elv,
            )
        tri_cache = _triangulate_faces(faces)
        panels = extract_vlm_panels_from_faces(
            faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord, _tri_cache=tri_cache
        )
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        b_ref = max(float(ref_span_m), 1e-3)
        ar = (b_ref * b_ref) / s_ref

        cal = self.calibration
        re = max(speed_mps * c_ref / self.nu, 1.0e3)
        cf_lam = 1.328 / math.sqrt(re)
        vert_wetted = self._vertical_wetted_area(faces, _tri_cache=tri_cache)
        wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5) if panels else 2.0
        re_ratio = max(cal.cd0_re_ref / re, 0.25) ** cal.cd0_re_exp
        # Physical folded-nose blunt/step drag verified by level-(4,5) OpenFOAM thickness sweep:
        # <= 2.0mm (~3 folds) is neutral; thicker 4-5 fold stacks add ~0.20 * (t_nose - 2mm) / c_ref.
        cd0_thick = 0.20 * max(0.0, (float(nose_thickness_m) - 0.0020) / c_ref)
        cd0_form = cal.cd0_form_offset * re_ratio + cal.cd0_layer_drag * max(0, int(layer_count) - 2) + cd0_thick
        cd0 = max(2.0 * cf_lam * wet_ratio + cd0_form, 0.008)

        if len(panels) < 2:
            self._last_speed_invariants = (float(wet_ratio), 0.0)
            return VLMPolar(
                cl0=0.0,
                cl_alpha=0.0,
                cm0=0.0,
                cm_alpha=0.0,
                cd0=max(cd0, 0.4),
                induced_k=1.0,
                cl_max=0.0,
                stall_alpha_deg=10.0,
                panel_count=len(panels),
                ref_area_m2=s_ref,
                ref_chord_m=c_ref,
                ref_span_m=b_ref,
                static_margin_norm=0.0,
                dihedral_deg=dihedral_deg,
                elevon_deg=elevon_deg,
                valid=False,
            )

        a_arr = np.stack([p.bound_a for p in panels], axis=0)
        b_arr = np.stack([p.bound_b for p in panels], axis=0)
        eps_once = self._effective_core_eps(a_arr, b_arr)
        pts_arr = np.stack([p.collocation for p in panels], axis=0)
        norms_arr = np.stack([p.normal for p in panels], axis=0)
        xp = self.backend.xp
        v_bound_aic = self._bound_vortex_tensor_xp(pts_arr, a_arr, b_arr, zero_diag=False, eps=eps_once)
        v_wake_aic = self._trailing_wake_tensor_xp(pts_arr, a_arr, b_arr, eps=eps_once)
        aic_xp = xp.sum((v_bound_aic + v_wake_aic) * xp.asarray(norms_arr, dtype=xp.float64)[:, None, :], axis=-1)
        diag_scale = xp.maximum(xp.mean(xp.abs(xp.diag(aic_xp))), 1.0e-12)
        aic = self.backend.to_numpy(aic_xp - xp.eye(len(panels), dtype=xp.float64) * (self.tikhonov_reg * diag_scale))
        mids_arr = 0.5 * (a_arr + b_arr)
        wake_mat = self.backend.to_numpy(
            self._trailing_wake_tensor_xp(mids_arr, a_arr, b_arr, eps=eps_once)
            + self._bound_vortex_tensor_xp(mids_arr, a_arr, b_arr, zero_diag=True, eps=eps_once)
        )
        alphas_deg = [-2.0, 2.0, 6.0, 10.0]
        cls, cdis, cms, rolls, yaws = self._solve_alphas_batch(
            panels, aic, alphas_deg, speed_mps, cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat, eps=eps_once
        )

        alphas_rad = np.radians(alphas_deg)
        cl_slope, cl0 = np.polyfit(alphas_rad, cls, 1)
        cm_slope, cm0 = np.polyfit(alphas_rad, cms, 1)

        # Low-AR viscous correction (SSOT via milcy.aero.aero_model)
        ar_safe = max(ar, 0.2)
        cl_scale = low_ar_cl_scale(ar_safe, cal.low_ar_cl_alpha_blend)

        cl_alpha = float(np.clip(cl_slope * cl_scale, 0.3, 2.0 * math.pi))
        cl0_cal = float(cl0) * cl_scale + float(cal.cl0_bias)
        cm_alpha = float(np.clip(cm_slope * cl_scale + cal.x_ac_shift_c * cl_alpha, -3.0, 1.0))
        cm0_cal = float(cm0) * cl_scale + cal.cm0_bias + cal.x_ac_shift_c * cl0_cal

        # Preserve VLM inviscid span efficiency e_vlm from Trefftz-plane drag, scaled by viscous e_cap
        cl_raw_sq = np.array([c * c for c in cls], dtype=float)
        denom_raw = float(np.dot(cl_raw_sq, cl_raw_sq))
        if denom_raw > 1e-8:
            k_inviscid = float(np.dot(cl_raw_sq, cdis) / denom_raw)
            e_vlm = float(np.clip(1.0 / max(math.pi * ar_safe * k_inviscid, 1.0e-6), 0.35, 1.25))
        else:
            e_vlm = 0.85
        induced_k = induced_k_effective(ar_safe, cal.oswald_efficiency_cap, e_vlm)

        sm = -cm_alpha / max(cl_alpha, 0.2)
        static_margin_norm = float(np.clip(sm / 0.30, 0.0, 1.0)) if sm > 0.0 else 0.0

        stall_alpha_deg = float(np.clip(22.0 - 2.5 * ar + cal.stall_alpha_offset_deg, 10.0, 24.0))
        polhamus_kv = polhamus_kv_effective(ar_safe, cal.polhamus_kv)
        a_stall_rad = math.radians(stall_alpha_deg)
        cl_vortex_stall = polhamus_kv * (math.sin(a_stall_rad) ** 2) * abs(math.cos(a_stall_rad))
        cl_max = float(np.clip(cl0_cal + cl_alpha * a_stall_rad + cl_vortex_stall, 0.55, 1.65))
        cn_beta, cy_beta, cl_beta, cn_r_phys = _estimate_lateral_derivatives_full(
            faces=faces, cg_m=cg_m, ref_area_m2=s_ref, ref_span_m=b_ref, dihedral_deg=dihedral_deg, _tri_cache=tri_cache
        )
        self._last_speed_invariants = (float(wet_ratio), float(cn_r_phys))
        # Geometry-scaled dynamic damping derivatives (normal-projected strip theory)
        cg_x_val = float(cg_m[0])
        cg_y_val = float(cg_m[1])
        cg_z_val = float(cg_m[2])
        x_arm_sq = sum(
            p.area
            * (
                (float(p.collocation[0]) - cg_x_val) * float(p.normal[1])
                - (float(p.collocation[1]) - cg_y_val) * float(p.normal[0])
            )
            ** 2
            for p in panels
        )
        z_arm_sq = sum(
            p.area
            * (
                (float(p.collocation[2]) - cg_z_val) * float(p.normal[1])
                - (float(p.collocation[1]) - cg_y_val) * float(p.normal[2])
            )
            ** 2
            for p in panels
        )
        cm_q_strip = -2.0 * cl_alpha * (x_arm_sq / max(s_ref * c_ref * c_ref, 1.0e-7))
        cm_q_geom = float(np.clip(cm_q_strip * (abs(cal.cm_q_base) / 0.95) - 0.05, -1.5, -0.08))
        cm_alpha_dot_geom = float(np.clip(0.35 * cm_q_geom, -0.50, -0.04))
        cl_p_strip = -2.0 * cl_alpha * (z_arm_sq / max(s_ref * b_ref * b_ref, 1.0e-7))
        cl_p_geom = float(np.clip(cl_p_strip * (abs(cal.cl_p_base) / 0.50) - 0.02, -0.80, -0.06))
        # Physical yaw damping strictly proportional to vertical-surface quadratic moment arm (x_cg - x_v)^2
        cn_r_geom = float(
            np.clip(
                cn_r_phys * (abs(cal.cn_r_base) / 0.22) - 0.02 * (float(cd0) / 0.025),
                -0.50,
                -0.015,
            )
        )

        polar = VLMPolar(
            cl0=cl0_cal,
            cl_alpha=cl_alpha,
            cm0=cm0_cal,
            cm_alpha=cm_alpha,
            cd0=float(cd0),
            induced_k=float(induced_k),
            cl_max=cl_max,
            stall_alpha_deg=stall_alpha_deg,
            panel_count=len(panels),
            ref_area_m2=s_ref,
            ref_chord_m=c_ref,
            ref_span_m=b_ref,
            static_margin_norm=static_margin_norm,
            dihedral_deg=float(dihedral_deg),
            elevon_deg=float(elevon_deg),
            cl_roll0=float(np.mean(rolls)),
            cn_yaw0=float(np.mean(yaws)),
            cn_beta=cn_beta,
            cy_beta=cy_beta,
            cl_beta=cl_beta,
            polhamus_kv=polhamus_kv,
            cm_q=float(cm_q_geom),
            cl_p=float(cl_p_geom),
            cn_r=float(cn_r_geom),
            ref_speed_mps=spd,
            cd0_re_exp=float(cal.cd0_re_exp),
            x_ac_shift_c=float(cal.x_ac_shift_c),
            polhamus_cm_coeff=0.08,
            cm_alpha_dot=float(cm_alpha_dot_geom),
            valid=True,
        )
        if not self.polar_is_finite(polar):
            self._last_speed_invariants = None
            return self._invalid_polar(
                ref_area_m2=s_ref,
                ref_chord_m=c_ref,
                ref_span_m=b_ref,
                dihedral_deg=raw_dih,
                elevon_deg=raw_elv,
                panel_count=len(panels),
            )
        return polar
