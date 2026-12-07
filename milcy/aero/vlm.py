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
from dataclasses import dataclass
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
    cm_q: float = -0.95              # Pitch damping derivative (CFD-calibrated)
    cl_p: float = -0.50              # Roll damping derivative (CFD-calibrated)
    cn_r: float = -0.22              # Yaw damping derivative (CFD-calibrated)
    ref_speed_mps: float = 8.0       # Reference speed at which cd0 was evaluated
    cd0_re_exp: float = 0.35         # Reynolds scaling exponent for dynamic cd0
    x_ac_shift_c: float = 0.0        # Calibrated aerodynamic center shift (synced with calibration.py)
    polhamus_cm_coeff: float = 0.08  # Leading-edge vortex pitch-moment coupling dCm/dCL_vortex
    cm_alpha_dot: float = -0.20      # Unsteady downwash-lag pitch damping derivative
    valid: bool = True         # False for degenerate non-lifting meshes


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


def _triangulate_faces_with_groups(
    faces: Sequence[object],
    skip_winglet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Vectorized fan triangulation of faces returning ``(tri_arr, n_vec, n_mag, face_groups)``."""
    tri_list: List[Tuple[object, object, object]] = []
    face_groups: List[str] = []
    for f in faces:
        grp = str(getattr(f, "group", ""))
        if skip_winglet and grp.startswith("winglet"):
            continue
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        v0 = arr[0]
        for k in range(1, len(arr) - 1):
            tri_list.append((v0, arr[k], arr[k + 1]))
            face_groups.append(grp)
    if not tri_list:
        empty3 = np.empty((0, 3, 3), dtype=float)
        return empty3, np.empty((0, 3), dtype=float), np.empty((0,), dtype=float), []
    tri_arr = np.asarray(tri_list, dtype=float)  # (T, 3, 3)
    e1 = tri_arr[:, 1] - tri_arr[:, 0]
    e2 = tri_arr[:, 2] - tri_arr[:, 0]
    nx = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    ny = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    nz = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    n_vec = np.stack((nx, ny, nz), axis=-1)
    n_mag = np.sqrt(nx * nx + ny * ny + nz * nz)
    return tri_arr, n_vec, n_mag, face_groups


def _triangulate_faces(
    faces: Sequence[object],
    skip_winglet: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch fan-triangulate faces into (tris[T,3,3], n_vec[T,3], n_mag[T]) without 1D np.cross."""
    tris, n_vec, n_mag, _ = _triangulate_faces_with_groups(faces, skip_winglet=skip_winglet)
    return tris, n_vec, n_mag


def _estimate_lateral_derivatives_full(
    faces: Sequence[object],
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_span_m: float,
    dihedral_deg: float = 0.0,
    _tri_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]] = None,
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

    _tc = _tri_cache if _tri_cache is not None else _triangulate_faces_with_groups(faces)
    tri_all, n_vec_all, n_mag_all = _tc[0], _tc[1], _tc[2]
    zones: dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if tri_all.shape[0] > 0:
        area_mask = (0.5 * n_mag_all) >= 1.0e-6
        if np.any(area_mask):
            t_v = tri_all[area_mask]
            nz_abs = np.abs(n_vec_all[area_mask, 2]) / n_mag_all[area_mask]
            # Smooth ramp weight from 33.4 deg (nz=0.55) to 53.1 deg (nz=0.80) avoids step
            # discontinuities at 30 deg dihedral and prevents double-counting main-wing dihedral.
            w_vert = np.clip((nz_abs - 0.55) / 0.25, 0.0, 1.0)
            w_mask = w_vert > 1.0e-6
            if np.any(w_mask):
                t_v = t_v[w_mask]
                w_v = w_vert[w_mask]
                z_mean = np.mean(t_v[:, :, 2], axis=1)
                for z_name, z_mask in (
                    ("left", z_mean < -0.01),
                    ("center", (z_mean >= -0.01) & (z_mean <= 0.01)),
                    ("right", z_mean > 0.01),
                ):
                    if np.any(z_mask):
                        zones[z_name] = (t_v[z_mask], w_v[z_mask])

    sv_total = 0.0
    cy_beta_accum = 0.0
    moment_yaw_arm = 0.0        # sum(cl_alpha_v * Sv * (cg_x - x_v)): positive when behind CG -> cn_beta < 0
    moment_yaw_damp_arm = 0.0   # sum(cl_alpha_v * Sv * (cg_x - x_v)^2): quadratic moment arm for Cn_r
    moment_roll_arm = 0.0       # sum(cl_alpha_v * Sv * (y_v - cg_y)): positive when above CG -> cl_beta < 0

    for zone_name, (z_tris, z_weights) in zones.items():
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
        pxf = px_flat[:, None]
        pyf = py_flat[:, None]
        x0, y0 = z_tris[:, 0, 0][None, :], z_tris[:, 0, 1][None, :]
        x1, y1 = z_tris[:, 1, 0][None, :], z_tris[:, 1, 1][None, :]
        x2, y2 = z_tris[:, 2, 0][None, :], z_tris[:, 2, 1][None, :]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        ok = np.abs(det) >= 1.0e-12
        sdet = np.where(ok, det, 1.0)
        u = ((y1 - y2) * (pxf - x2) + (x2 - x1) * (pyf - y2)) / sdet
        v = ((y2 - y0) * (pxf - x2) + (x0 - x2) * (pyf - y2)) / sdet
        w = 1.0 - u - v
        hit = ok & (u >= -1.0e-6) & (v >= -1.0e-6) & (w >= -1.0e-6)
        weight_grid = np.max(np.where(hit, z_weights[None, :], 0.0), axis=1)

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
    _tri_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]] = None,
) -> List[VLMPanel]:
    """Sample folded 3D origami faces onto a structured spanwise-chordwise VLM lattice."""
    _tc = _tri_cache if _tri_cache is not None else _triangulate_faces_with_groups(faces)
    tri_all, n_vec_all, n_mag_all = _tc[0], _tc[1], _tc[2]
    if tri_all.shape[0] == 0:
        return []
    area_mask = (0.5 * n_mag_all) >= min_panel_area
    if not np.any(area_mask):
        return []

    t_valid = tri_all[area_mask]
    n_valid = n_vec_all[area_mask] / n_mag_all[area_mask, None]
    flip_y = n_valid[:, 1] < 0.0
    if np.any(flip_y):
        n_valid = np.where(flip_y[:, None], -n_valid, n_valid)
    z_tri_mean = np.mean(t_valid[:, :, 2], axis=1)

    # Single geometric criterion (|n_z| > 0.42): low-angle winglets stay unified in lifting_tris
    # so co-planar winglet/tip faces never split into duplicate overlapping vortex sheets (ISS-201).
    is_steep_tip = (np.abs(z_tri_mean) > 0.015) & (np.abs(n_valid[:, 2]) > 0.42)
    winglet_tris: dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"left": [], "right": []}
    if np.any(is_steep_tip):
        for idx_w in np.nonzero(is_steep_tip)[0]:
            w_tri = t_valid[idx_w]
            w_n = n_valid[idx_w]
            side_key = "left" if float(z_tri_mean[idx_w]) < 0.0 else "right"
            if abs(float(w_n[1])) < 1.0e-3:
                target_z = -1.0 if side_key == "left" else 1.0
                if float(w_n[2]) * target_z < 0.0:
                    w_n = -w_n
            winglet_tris[side_key].append((w_tri, w_n))

    lift_mask = (~is_steep_tip) & (np.abs(n_valid[:, 1]) >= 0.25)
    if not np.any(lift_mask):
        return []

    tri_arr = t_valid[lift_mask]   # (T, 3, 3)
    norm_arr = n_valid[lift_mask]  # (T, 3)
    x_min, x_max = float(np.min(tri_arr[:, :, 0])), float(np.max(tri_arr[:, :, 0]))
    z_min, z_max = float(np.min(tri_arr[:, :, 2])), float(np.max(tri_arr[:, :, 2]))
    if (z_max - z_min) < 1e-3 or (x_max - x_min) < 1e-3:
        return []

    # Pre-pack triangle X-Z barycentric factors for fast vectorized point-in-triangle filtering
    tx0, tz0 = tri_arr[:, 0, 0], tri_arr[:, 0, 2]
    tx1, tz1 = tri_arr[:, 1, 0], tri_arr[:, 1, 2]
    tx2, tz2 = tri_arr[:, 2, 0], tri_arr[:, 2, 2]
    ty0, ty1, ty2 = tri_arr[:, 0, 1], tri_arr[:, 1, 1], tri_arr[:, 2, 1]
    dz12 = tz1 - tz2
    dx21 = tx2 - tx1
    dz20 = tz2 - tz0
    dx02 = tx0 - tx2
    dets = dz12 * dx02 + dx21 * (tz0 - tz2)
    valid_det = np.abs(dets) >= 1e-12
    safe_dets = np.where(valid_det, dets, 1.0)
    dz12_s = dz12 / safe_dets
    dx21_s = dx21 / safe_dets
    dz20_s = dz20 / safe_dets
    dx02_s = dx02 / safe_dets
    t_zlo = np.minimum(np.minimum(tz0, tz1), tz2) - 1.0e-5
    t_zhi = np.maximum(np.maximum(tz0, tz1), tz2) + 1.0e-5

    def sample_surface(px: float, pz: float) -> Optional[Tuple[float, np.ndarray]]:
        u = dz12_s * (px - tx2) + dx21_s * (pz - tz2)
        v = dz20_s * (px - tx2) + dx02_s * (pz - tz2)
        w = 1.0 - u - v
        mask = valid_det & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if not np.any(mask):
            return None
        idxs = np.nonzero(mask)[0]
        ys = u[idxs] * ty0[idxs] + v[idxs] * ty1[idxs] + w[idxs] * ty2[idxs]
        best_i = int(np.argmax(ys))
        return float(ys[best_i]), norm_arr[idxs[best_i]]

    def sample_surface_batch(
        pxs: np.ndarray, pzs: np.ndarray
    ) -> List[Optional[Tuple[float, np.ndarray]]]:
        dx_m = pxs[:, None] - tx2[None, :]
        dz_m = pzs[:, None] - tz2[None, :]
        u = dz12_s[None, :] * dx_m + dx21_s[None, :] * dz_m
        v = dz20_s[None, :] * dx_m + dx02_s[None, :] * dz_m
        w = 1.0 - u - v
        mask = valid_det[None, :] & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        has_hit = np.any(mask, axis=1)
        out: List[Optional[Tuple[float, np.ndarray]]] = [None] * pxs.shape[0]
        if not np.any(has_hit):
            return out
        hit_rows = np.nonzero(has_hit)[0]
        ys_sub = u[hit_rows] * ty0[None, :] + v[hit_rows] * ty1[None, :] + w[hit_rows] * ty2[None, :]
        ys_masked = np.where(mask[hit_rows], ys_sub, -np.inf)
        best_cols = np.argmax(ys_masked, axis=1)
        best_ys = ys_masked[np.arange(hit_rows.shape[0]), best_cols]
        for r_i, row_idx in enumerate(hit_rows):
            out[int(row_idx)] = (float(best_ys[r_i]), norm_arr[int(best_cols[r_i])])
        return out

    elevon_rad = math.radians(float(elevon_deg))
    z_edges = np.linspace(z_min, z_max, n_span + 1)

    # Pre-stack triangle edges (M, 3) for exact analytic 1D z-plane intersection (zero quantization error)
    edge_xa = np.stack((tx0, tx1, tx2), axis=1)
    edge_xb = np.stack((tx1, tx2, tx0), axis=1)
    edge_za = np.stack((tz0, tz1, tz2), axis=1)
    edge_zb = np.stack((tz1, tz2, tz0), axis=1)
    edge_dz = edge_zb - edge_za
    edge_dx = edge_xb - edge_xa

    # Pre-probe chord extents along shared spanwise stations z_edges so adjacent panels share
    # identical bound-vortex endpoints (preserving Helmholtz vortex-filament continuity).
    def _probe_chord_at_z(z_val: float) -> Optional[Tuple[float, float]]:
        z_cand = valid_det & (t_zlo <= z_val) & (z_val <= t_zhi)
        if not np.any(z_cand):
            return None
        za = edge_za[z_cand]
        zb = edge_zb[z_cand]
        dz = edge_dz[z_cand]
        xa = edge_xa[z_cand]
        xb = edge_xb[z_cand]
        dx = edge_dx[z_cand]
        z_tol = 1.0e-9
        # Non-horizontal edges crossing or touching z_val
        non_horiz = np.abs(dz) > 1.0e-12
        cross_mask = non_horiz & (np.minimum(za, zb) - z_tol <= z_val) & (z_val <= np.maximum(za, zb) + z_tol)
        safe_dz = np.where(non_horiz, dz, 1.0)
        t_hit = np.clip((z_val - za) / safe_dz, 0.0, 1.0)
        x_cross = xa + t_hit * dx
        # Horizontal edges lying on z_val contribute both endpoints
        horiz_hit = (~non_horiz) & (np.abs(za - z_val) <= z_tol)
        x_hits_list: List[np.ndarray] = []
        if np.any(cross_mask):
            x_hits_list.append(x_cross[cross_mask])
        if np.any(horiz_hit):
            x_hits_list.append(xa[horiz_hit])
            x_hits_list.append(xb[horiz_hit])
        if not x_hits_list:
            return None
        x_all = np.concatenate(x_hits_list) if len(x_hits_list) > 1 else x_hits_list[0]
        x_all = x_all[np.isfinite(x_all)]
        if x_all.size < 2:
            return None
        x_le = float(np.max(x_all))
        x_te = float(np.min(x_all))
        if (x_le - x_te) <= 1.0e-6:
            return None
        return x_le, x_te  # (x_le, x_te)

    z_span = z_max - z_min
    dz_nom = z_span / float(n_span)
    eps_z_nom = max(1.0e-3 * z_span, 0.10 * dz_nom)

    def _bracket_chord(z_val: float, base: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        cands = [c for c in (base, _probe_chord_at_z(z_val - eps_z_nom), _probe_chord_at_z(z_val + eps_z_nom)) if c is not None]
        return (max(c[0] for c in cands), min(c[1] for c in cands)) if cands else base

    mid_chords: List[Optional[Tuple[float, float]]] = []
    for j in range(n_span):
        zm_j = 0.5 * (float(z_edges[j]) + float(z_edges[j + 1]))
        mc = _probe_chord_at_z(zm_j)
        if mc is None or (mc[0] - mc[1]) < 8.0e-3 or abs(zm_j) < 0.25 * dz_nom:
            mc = _bracket_chord(zm_j, mc)
        mid_chords.append(mc)
    for j in range(1, n_span - 1):
        adj_mc = [c[0] - c[1] for c in (mid_chords[j - 1], mid_chords[j + 1]) if c is not None]
        mc = mid_chords[j]
        if adj_mc and ((mc[0] - mc[1]) if mc is not None else 0.0) < 0.25 * max(adj_mc):
            mid_chords[j] = _bracket_chord(0.5 * (float(z_edges[j]) + float(z_edges[j + 1])), mc)

    edge_chords: List[Optional[Tuple[float, float]]] = []
    edge_bracketed: List[bool] = []
    for j_e in range(n_span + 1):
        z_probe = float(z_edges[j_e])
        if j_e == 0:
            z_probe = z_min + 1.0e-3 * z_span
        elif j_e == n_span:
            z_probe = z_max - 1.0e-3 * z_span
        ec = _probe_chord_at_z(z_probe)
        bracketed = False
        if 0 < j_e < n_span:
            adj_c = [c for c in (mid_chords[j_e - 1], mid_chords[j_e]) if c is not None]
            min_ec = max(4.0e-3, 0.25 * max((c[0] - c[1] for c in adj_c), default=0.0))
            if ec is None or (ec[0] - ec[1]) < min_ec:
                ec = _bracket_chord(z_probe, ec)
                bracketed = ec is not None
                if (ec is None or (ec[0] - ec[1]) < min_ec) and adj_c:
                    ec = (max(c[0] for c in adj_c), min(c[1] for c in adj_c))
                    bracketed = True
        edge_chords.append(ec)
        edge_bracketed.append(bracketed)

    def _sample_edge_y(x_qc: float, z_s: float, j_edge: int, norm_v: np.ndarray, y_fb: float) -> float:
        if not edge_bracketed[j_edge]:
            sp = sample_surface(x_qc, z_s)
            if sp is not None and float(np.dot(sp[1], norm_v)) >= 0.85:
                return float(sp[0])
            if not (0 < j_edge < n_span and sp is None):
                return y_fb
        hits = [
            float(sp[0])
            for sp in (sample_surface(x_qc, z_s - eps_z_nom), sample_surface(x_qc, z_s + eps_z_nom))
            if sp is not None and float(np.dot(sp[1], norm_v)) >= 0.85
        ]
        return sum(hits) / float(len(hits)) if hits else y_fb

    panels: List[VLMPanel] = []
    for j in range(n_span):
        za = float(z_edges[j])
        zb = float(z_edges[j + 1])
        zm = 0.5 * (za + zb)
        dz = zb - za

        mid_chord = mid_chords[j]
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
        if j == 0 and (x_le_a - x_te_a) < 4.0e-3:
            x_le_a, x_te_a = x_le_m, x_te_m
        if j == n_span - 1 and (x_le_b - x_te_b) < 4.0e-3:
            x_le_b, x_te_b = x_le_m, x_te_m

        x_edges_a = np.linspace(x_le_a, x_te_a, n_chord + 1)
        x_edges_b = np.linspace(x_le_b, x_te_b, n_chord + 1)
        x_edges_m = 0.5 * (x_edges_a + x_edges_b)
        za_sample = z_min + 1.0e-3 * z_span if j == 0 else za
        zb_sample = z_max - 1.0e-3 * z_span if j == n_span - 1 else zb

        # Batch 3-point chordwise midpoint + edge quarter-chord surface sampling (1 vectorized call/strip)
        xf_m_arr = x_edges_m[:-1]
        dc_arr = xf_m_arr - x_edges_m[1:]
        x_qc_a_arr = x_edges_a[:-1] - 0.25 * (x_edges_a[:-1] - x_edges_a[1:])
        x_qc_b_arr = x_edges_b[:-1] - 0.25 * (x_edges_b[:-1] - x_edges_b[1:])
        q_pxs = np.empty(5 * n_chord, dtype=float)
        q_pzs = np.empty(5 * n_chord, dtype=float)
        q_pxs[0 : 3 * n_chord : 3] = xf_m_arr - 0.25 * dc_arr
        q_pxs[1 : 3 * n_chord : 3] = xf_m_arr - 0.50 * dc_arr
        q_pxs[2 : 3 * n_chord : 3] = xf_m_arr - 0.75 * dc_arr
        q_pzs[0 : 3 * n_chord] = zm
        q_pxs[3 * n_chord : 4 * n_chord] = x_qc_a_arr
        q_pzs[3 * n_chord : 4 * n_chord] = za_sample
        q_pxs[4 * n_chord : 5 * n_chord] = x_qc_b_arr
        q_pzs[4 * n_chord : 5 * n_chord] = zb_sample
        strip_samples = sample_surface_batch(q_pxs, q_pzs)
        mid_samples = strip_samples[: 3 * n_chord]
        edge_a_samples = strip_samples[3 * n_chord : 4 * n_chord]
        edge_b_samples = strip_samples[4 * n_chord : 5 * n_chord]

        for ic in range(n_chord):
            xf, xb = float(x_edges_m[ic]), float(x_edges_m[ic + 1])
            dc = xf - xb
            if dc < 1.0e-4:
                continue
            x_qc_a = float(x_qc_a_arr[ic])
            x_qc_b = float(x_qc_b_arr[ic])
            x_tc = xf - 0.75 * dc

            # 3-point chordwise anti-aliased surface sampling along strip midpoint
            s_pts = mid_samples[3 * ic : 3 * ic + 3]
            valid_s = [s for s in s_pts if s is not None]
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
            if len(valid_s) == 3:
                n_avg = (valid_s[0][1] + valid_s[1][1] + valid_s[2][1]) / 3.0
            else:
                n_avg = np.mean(np.stack([s[1] for s in valid_s], axis=0), axis=0)
            n_norm = float(np.linalg.norm(n_avg))
            if n_norm < 1.0e-9:
                continue
            normal = (n_avg / n_norm).copy()

            # Sample shared spanwise vertices only when normal matches the strip plane
            # so steep folds/winglets cannot lift bound_a/bound_b away from collocation.
            ny_safe = max(abs(float(normal[1])), 0.50)
            dy_dz = -float(normal[2]) / ny_safe
            dy_dx = -float(normal[0]) / ny_safe
            ya_fb = yc + dy_dx * (x_qc_a - x_tc) + dy_dz * (za - zm)
            yb_fb = yc + dy_dx * (x_qc_b - x_tc) + dy_dz * (zb - zm)
            sa_pre = edge_a_samples[ic]
            sb_pre = edge_b_samples[ic]
            if not edge_bracketed[j] and sa_pre is not None:
                ya = float(sa_pre[0]) if float(np.dot(sa_pre[1], normal)) >= 0.85 else ya_fb
            else:
                ya = _sample_edge_y(x_qc_a, za_sample, j, normal, ya_fb)
            if not edge_bracketed[j + 1] and sb_pre is not None:
                yb = float(sb_pre[0]) if float(np.dot(sb_pre[1], normal)) >= 0.85 else yb_fb
            else:
                yb = _sample_edge_y(x_qc_b, zb_sample, j + 1, normal, yb_fb)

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


def _compute_damping_moment_arms_sq(
    panels: Sequence[VLMPanel],
    cg_m: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Return normal-projected pitch (x_arm_sq) and roll (z_arm_sq) quadratic moment arms."""
    cg_x, cg_y, cg_z = float(cg_m[0]), float(cg_m[1]), float(cg_m[2])
    x_arm_sq = 0.0
    z_arm_sq = 0.0
    for panel in panels:
        rx = float(panel.collocation[0]) - cg_x
        ry = float(panel.collocation[1]) - cg_y
        rz = float(panel.collocation[2]) - cg_z
        nx, ny, nz = float(panel.normal[0]), float(panel.normal[1]), float(panel.normal[2])
        x_arm_sq += panel.area * ((-ry * nx + rx * ny) ** 2)
        z_arm_sq += panel.area * ((-rz * ny + ry * nz) ** 2)
    return x_arm_sq, z_arm_sq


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
    ):
        """On-device vectorized (M, N, 3) trailing-vortex induced velocity tensor."""
        xp = self.backend.xp
        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]  # (M, 1, 3)
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        w_arr = np.asarray(wake_dir, dtype=float)
        w_norm = max(float(np.linalg.norm(w_arr)), 1.0e-12)
        wake = xp.asarray(w_arr / w_norm, dtype=xp.float64)[None, None, :]
        eps = self._effective_core_eps(a, b)
        eps2 = eps * eps

        def _semi_inf(origin):
            r = P - origin
            r_norm = xp.sqrt(xp.sum(r * r, axis=-1, keepdims=True) + eps2)
            cross = xp.stack((
                wake[..., 1] * r[..., 2] - wake[..., 2] * r[..., 1],
                wake[..., 2] * r[..., 0] - wake[..., 0] * r[..., 2],
                wake[..., 0] * r[..., 1] - wake[..., 1] * r[..., 0],
            ), axis=-1)
            dot_wr = xp.sum(wake * r, axis=-1, keepdims=True)
            denom = r_norm * (r_norm - dot_wr) + eps2
            return cross / (4.0 * math.pi * denom)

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

    def _bound_vortex_tensor_xp(self, pts: np.ndarray, a: np.ndarray, b: np.ndarray, zero_diag: bool = False):
        """On-device vectorized (M, N, 3) finite bound-vortex induced velocity tensor."""
        xp = self.backend.xp
        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]
        eps = self._effective_core_eps(a, b)
        eps2 = eps * eps

        r1 = P - A
        r2 = P - B
        r0 = B - A
        cross = xp.stack((
            r1[..., 1] * r2[..., 2] - r1[..., 2] * r2[..., 1],
            r1[..., 2] * r2[..., 0] - r1[..., 0] * r2[..., 2],
            r1[..., 0] * r2[..., 1] - r1[..., 1] * r2[..., 0],
        ), axis=-1)
        r0_sq = xp.sum(r0 * r0, axis=-1, keepdims=True)
        cross_sq = xp.sum(cross * cross, axis=-1, keepdims=True) + eps2 * r0_sq
        n1 = xp.sqrt(xp.sum(r1 * r1, axis=-1, keepdims=True) + eps2)
        n2 = xp.sqrt(xp.sum(r2 * r2, axis=-1, keepdims=True) + eps2)
        dot_term = xp.sum(r0 * r1, axis=-1, keepdims=True) / n1 - xp.sum(r0 * r2, axis=-1, keepdims=True) / n2
        v_bound = (dot_term / (4.0 * math.pi * cross_sq)) * cross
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

        if (
            not self.backend.is_gpu
            and abs(float(wake_dir[0]) + 1.0) < 1.0e-12
            and abs(float(wake_dir[1])) < 1.0e-12
            and abs(float(wake_dir[2])) < 1.0e-12
        ):
            # [PERF-08] 2D component-wise specialized wake=(-1,0,0) path (zero (N,N,3) temps)
            eps = self._effective_core_eps(a, b)
            eps2 = eps * eps
            inv4pi = 1.0 / (4.0 * math.pi)
            px, py, pz = pts[:, 0:1], pts[:, 1:2], pts[:, 2:3]
            ax, ay, az = a[None, :, 0], a[None, :, 1], a[None, :, 2]
            bx, by, bz = b[None, :, 0], b[None, :, 1], b[None, :, 2]
            r1x, r1y, r1z = px - ax, py - ay, pz - az
            r2x, r2y, r2z = px - bx, py - by, pz - bz
            r0x, r0y, r0z = bx - ax, by - ay, bz - az
            cx = r1y * r2z - r1z * r2y
            cy = r1z * r2x - r1x * r2z
            cz = r1x * r2y - r1y * r2x
            r0_sq = r0x * r0x + r0y * r0y + r0z * r0z
            c_sq = cx * cx + cy * cy + cz * cz + eps2 * r0_sq
            n1 = np.sqrt(r1x * r1x + r1y * r1y + r1z * r1z + eps2)
            n2 = np.sqrt(r2x * r2x + r2y * r2y + r2z * r2z + eps2)
            fac = ((r0x * r1x + r0y * r1y + r0z * r1z) / n1 - (r0x * r2x + r0y * r2y + r0z * r2z) / n2) * (inv4pi / c_sq)
            # wake=(-1,0,0): wake x r = (0, rz, -ry), dot(wake, r) = -rx -> denom = n*(n + rx) + eps2
            wb = inv4pi / (n2 * (n2 + r2x) + eps2)
            wa = inv4pi / (n1 * (n1 + r1x) + eps2)
            vx = fac * cx
            vy = fac * cy + wb * r2z - wa * r1z
            vz = fac * cz - wb * r2y + wa * r1y
            aic_np = vx * norms[:, 0:1] + vy * norms[:, 1:2] + vz * norms[:, 2:3]
            diag_scale_f = max(float(np.mean(np.abs(np.diag(aic_np)))), 1.0e-12)
            aic_np[np.arange(n), np.arange(n)] -= self.tikhonov_reg * diag_scale_f
            return aic_np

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

    def solve_alphas_batch(
        self,
        panels: Sequence[VLMPanel],
        aic: Optional[np.ndarray],
        alphas_deg: Sequence[float],
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: Optional[float] = None,
        wake_mat: Optional[np.ndarray] = None,
    ) -> Tuple[List[float], List[float], List[float], List[float], List[float]]:
        """Batch-solve multiple angles of attack with one LU factorization and precomputed Trefftz K_T.

        Invariant: fixed body-axis wake ``wake_dir = (-1.0, 0.0, 0.0)`` makes AIC, wake_mat,
        and the 2-point Gauss-Legendre Trefftz operator K_T independent of alpha.
        """
        wake_dir = (-1.0, 0.0, 0.0)
        assert wake_dir == (-1.0, 0.0, 0.0)
        n_pan = len(panels)
        k_alphas = len(alphas_deg)
        if k_alphas == 0:
            return [], [], [], [], []

        aic_eff = aic if aic is not None else self._build_aic(panels, wake_dir=wake_dir)
        if wake_mat is None:
            wake_mat = self._build_wake_matrix(panels, wake_dir=wake_dir)

        norms = np.stack([p.normal for p in panels], axis=0)
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        l_vecs = b - a
        mids = 0.5 * (a + b)
        cg = np.asarray(cg_m, dtype=float)
        r_arm = mids - cg[None, :]

        alphas_rad = np.radians(np.asarray(alphas_deg, dtype=float))
        cos_a = np.cos(alphas_rad)
        sin_a = np.sin(alphas_rad)
        v_inf_all = np.stack((-speed_mps * cos_a, speed_mps * sin_a, np.zeros(k_alphas, dtype=float)), axis=-1)  # (K, 3)

        rhs_all = -(norms @ v_inf_all.T)  # (N, K)
        try:
            gamma_all = np.linalg.solve(aic_eff, rhs_all)
        except np.linalg.LinAlgError:
            gamma_all, *_ = np.linalg.lstsq(aic_eff, rhs_all, rcond=None)

        q_dyn = 0.5 * self.rho * speed_mps * speed_mps
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        span_eff = float(ref_span_m) if ref_span_m is not None else max(float(np.max(b[:, 2]) - np.min(a[:, 2])), 1e-3)
        b_ref = max(span_eff, 1e-3)
        ar_eff = max((b_ref * b_ref) / s_ref, 0.2)

        # Precompute alpha-independent 2-point Gauss-Legendre Trefftz operator K_T (N, N) once
        a_e1, a_e2 = a[:, 1], a[:, 2]
        b_e1, b_e2 = b[:, 1], b[:, 2]
        ds_e1, ds_e2 = b_e1 - a_e1, b_e2 - a_e2
        eps_t2 = (0.25 * self._effective_core_eps(a, b)) ** 2
        gl_offset = 0.5 / math.sqrt(3.0)
        k_trefftz = np.zeros((n_pan, n_pan), dtype=float)
        inv_2pi = 1.0 / (2.0 * math.pi)
        for xi in (0.5 - gl_offset, 0.5 + gl_offset):
            q_e1 = a_e1 + xi * ds_e1
            q_e2 = a_e2 + xi * ds_e2
            d_b1 = q_e1[:, None] - b_e1[None, :]
            d_b2 = q_e2[:, None] - b_e2[None, :]
            r_b2 = d_b1 * d_b1 + d_b2 * d_b2 + eps_t2
            d_a1 = q_e1[:, None] - a_e1[None, :]
            d_a2 = q_e2[:, None] - a_e2[None, :]
            r_a2 = d_a1 * d_a1 + d_a2 * d_a2 + eps_t2
            k_e1 = ((d_b2 / r_b2) - (d_a2 / r_a2)) * inv_2pi
            k_e2 = ((-d_b1 / r_b2) + (d_a1 / r_a2)) * inv_2pi
            k_trefftz += 0.5 * (k_e1 * ds_e2[:, None] - k_e2 * ds_e1[:, None])
        flux_all = k_trefftz @ gamma_all  # (N, K)
        trefftz_drag_all = -0.5 * self.rho * np.sum(gamma_all * flux_all, axis=0)  # (K,)

        v_ind_all = np.einsum("ijk,ja->aik", wake_mat, gamma_all)  # (K, N, 3)
        v_eff_all = v_inf_all[:, None, :] + v_ind_all
        # Explicit 3-component cross products (K, N, 3)
        l_b = l_vecs[None, :, :]
        f_cross = np.stack((
            v_eff_all[..., 1] * l_b[..., 2] - v_eff_all[..., 2] * l_b[..., 1],
            v_eff_all[..., 2] * l_b[..., 0] - v_eff_all[..., 0] * l_b[..., 2],
            v_eff_all[..., 0] * l_b[..., 1] - v_eff_all[..., 1] * l_b[..., 0],
        ), axis=-1)
        f_panels_all = (self.rho * gamma_all.T)[:, :, None] * f_cross
        total_forces = np.sum(f_panels_all, axis=1)  # (K, 3)
        r_b = r_arm[None, :, :]
        m_panels_all = np.stack((
            r_b[..., 1] * f_panels_all[..., 2] - r_b[..., 2] * f_panels_all[..., 1],
            r_b[..., 2] * f_panels_all[..., 0] - r_b[..., 0] * f_panels_all[..., 2],
            r_b[..., 0] * f_panels_all[..., 1] - r_b[..., 1] * f_panels_all[..., 0],
        ), axis=-1)
        total_moments = np.sum(m_panels_all, axis=1)  # (K, 3)

        cls: List[float] = []
        cdis: List[float] = []
        cms: List[float] = []
        rolls: List[float] = []
        yaws: List[float] = []
        qs = q_dyn * s_ref
        qsb = qs * b_ref
        qsc = qs * c_ref
        for idx in range(k_alphas):
            fx, fy = float(total_forces[idx, 0]), float(total_forces[idx, 1])
            ca_i, sa_i = float(cos_a[idx]), float(sin_a[idx])
            cl = (fx * sa_i + fy * ca_i) / qs
            cdi_trefftz = float(trefftz_drag_all[idx]) / qs
            if math.isfinite(cdi_trefftz) and cdi_trefftz > 0.0:
                cdi = cdi_trefftz
            else:
                drag_raw = (-fx * ca_i + fy * sa_i) / qs
                cdi = max(drag_raw, (cl * cl) / (math.pi * ar_eff), 0.0)
            cls.append(float(cl))
            cdis.append(float(cdi))
            cms.append(float(total_moments[idx, 2]) / qsc)
            rolls.append(float(total_moments[idx, 0]) / qsb)
            yaws.append(float(total_moments[idx, 1]) / qsb)
        return cls, cdis, cms, rolls, yaws

    @staticmethod
    def _vertical_wetted_area(
        faces: Sequence[object],
        _tri_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]] = None,
    ) -> float:
        """Deduplicated vertical keel/non-lifting surface projected area per span zone (SSOT with CFD calibration)."""
        if _tri_cache is not None and len(_tri_cache) == 4:
            tri_all, n_vec_all, n_mag_all, face_groups = _tri_cache
        else:
            tri_all, n_vec_all, n_mag_all, face_groups = _triangulate_faces_with_groups(faces)
        vert_zones: dict[str, np.ndarray] = {}
        if tri_all.shape[0] > 0:
            not_wl = np.fromiter((not g.startswith("winglet") for g in face_groups), dtype=bool, count=len(face_groups))
            valid_m = not_wl & (n_mag_all > 1.0e-10)
            if np.any(valid_m):
                ny_ratio = np.zeros(tri_all.shape[0], dtype=float)
                ny_ratio[valid_m] = np.abs(n_vec_all[valid_m, 1]) / n_mag_all[valid_m]
                z_mean = np.mean(tri_all[:, :, 2], axis=1)
                center_mask = valid_m & (ny_ratio < 0.25) & (np.abs(z_mean) <= 0.015)
                if np.any(center_mask):
                    vert_zones["center"] = tri_all[center_mask]
        vert_wetted = 0.0
        for _tarr in vert_zones.values():
            if _tarr.shape[0] == 0:
                continue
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
        return self.evaluate_mesh_multi_speed(
            faces=faces, cg_m=cg_m, ref_area_m2=ref_area_m2, ref_chord_m=ref_chord_m,
            ref_span_m=ref_span_m, speeds=(speed_mps,), elevon_deg=elevon_deg,
            dihedral_deg=dihedral_deg, n_span=n_span, n_chord=n_chord,
            layer_count=layer_count, nose_thickness_m=nose_thickness_m,
        )[0]

    def evaluate_mesh_multi_speed(
        self,
        faces: Sequence[object],
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: float,
        speeds: Sequence[float] = (8.0,),
        elevon_deg: float = 0.0,
        dihedral_deg: float = 0.0,
        n_span: int = 8,
        n_chord: int = 4,
        layer_count: int = 4,
        nose_thickness_m: float = 0.0,
    ) -> List[VLMPolar]:
        """Solve inviscid VLM once (batched 4-alpha LU + Trefftz matrix) and derive exact speed-specific polars."""
        tri_cache = _triangulate_faces_with_groups(faces)
        panels = extract_vlm_panels_from_faces(
            faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord, _tri_cache=tri_cache
        )
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        b_ref = max(float(ref_span_m), 1e-3)
        ar = (b_ref * b_ref) / s_ref

        cal = self.calibration
        vert_wetted = self._vertical_wetted_area(faces, _tri_cache=tri_cache)
        wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5) if panels else 2.0
        cd0_thick = 0.20 * max(0.0, (float(nose_thickness_m) - 0.0020) / c_ref)

        def _cd0_for_speed(spd: float) -> float:
            re = max(float(spd) * c_ref / self.nu, 1.0e3)
            cf_lam = 1.328 / math.sqrt(re)
            re_ratio = max(cal.cd0_re_ref / re, 0.25) ** cal.cd0_re_exp
            cd0_form = cal.cd0_form_offset * re_ratio + cal.cd0_layer_drag * max(0, int(layer_count) - 2) + cd0_thick
            return max(2.0 * cf_lam * wet_ratio + cd0_form, 0.008)

        if len(panels) < 2:
            return [
                VLMPolar(
                    cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0,
                    cd0=max(_cd0_for_speed(spd), 0.4), induced_k=1.0, cl_max=0.0,
                    stall_alpha_deg=10.0, panel_count=len(panels),
                    ref_area_m2=s_ref, ref_chord_m=c_ref, ref_span_m=b_ref,
                    static_margin_norm=0.0, dihedral_deg=dihedral_deg,
                    elevon_deg=elevon_deg, ref_speed_mps=float(spd), valid=False,
                )
                for spd in speeds
            ]

        aic = self._build_aic(panels)
        wake_mat = self._build_wake_matrix(panels)
        alphas_deg = [-2.0, 2.0, 6.0, 10.0]
        speed_ref = float(speeds[0])
        cls, cdis, cms, rolls, yaws = self.solve_alphas_batch(
            panels, aic, alphas_deg, speed_ref, cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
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
        # Geometry-scaled dynamic damping derivatives (3D normal-projected strip theory)
        x_arm_sq, z_arm_sq = _compute_damping_moment_arms_sq(panels, cg_m)
        cm_q_strip = -2.0 * cl_alpha * (x_arm_sq / max(s_ref * c_ref * c_ref, 1.0e-7))
        cm_q_geom = float(np.clip(cm_q_strip * (abs(cal.cm_q_base) / 0.95) - 0.05, -1.5, -0.08))
        cm_alpha_dot_geom = float(np.clip(0.35 * cm_q_geom, -0.50, -0.04))
        cl_p_strip = -2.0 * cl_alpha * (z_arm_sq / max(s_ref * b_ref * b_ref, 1.0e-7))
        cl_p_geom = float(np.clip(cl_p_strip * (abs(cal.cl_p_base) / 0.50) - 0.02, -0.80, -0.06))
        cl_roll0_val, cn_yaw0_val = float(np.mean(rolls)), float(np.mean(yaws))
        cn_r_base_scale = abs(cal.cn_r_base) / 0.22
        out_polars: List[VLMPolar] = []
        for spd in speeds:
            cd0_s = _cd0_for_speed(spd)
            cn_r_geom = float(np.clip(cn_r_phys * cn_r_base_scale - 0.02 * (cd0_s / 0.025), -0.50, -0.015))
            out_polars.append(
                VLMPolar(
                    cl0=cl0_cal, cl_alpha=cl_alpha, cm0=cm0_cal, cm_alpha=cm_alpha,
                    cd0=float(cd0_s), induced_k=float(induced_k), cl_max=cl_max,
                    stall_alpha_deg=stall_alpha_deg, panel_count=len(panels),
                    ref_area_m2=s_ref, ref_chord_m=c_ref, ref_span_m=b_ref,
                    static_margin_norm=static_margin_norm, dihedral_deg=float(dihedral_deg),
                    elevon_deg=float(elevon_deg), cl_roll0=cl_roll0_val, cn_yaw0=cn_yaw0_val,
                    cn_beta=cn_beta, cy_beta=cy_beta, cl_beta=cl_beta, polhamus_kv=polhamus_kv,
                    cm_q=float(cm_q_geom), cl_p=float(cl_p_geom), cn_r=cn_r_geom,
                    ref_speed_mps=float(spd), cd0_re_exp=float(cal.cd0_re_exp),
                    x_ac_shift_c=float(cal.x_ac_shift_c), polhamus_cm_coeff=0.08,
                    cm_alpha_dot=float(cm_alpha_dot_geom), valid=True,
                )
            )
        return out_polars
