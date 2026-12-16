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
    cm_q: float = -0.95              # Pitch damping derivative (CFD-calibrated)
    cl_p: float = -0.50              # Roll damping derivative (CFD-calibrated)
    cn_r: float = -0.22              # Yaw damping derivative (CFD-calibrated)
    ref_speed_mps: float = 8.0       # Reference speed at which cd0 was evaluated
    cd0_re_exp: float = 0.35         # Reynolds scaling exponent for dynamic cd0
    cd0_lam: Optional[float] = None      # Laminar skin-friction cd0 component (Re^-0.5)
    cd0_re_form: Optional[float] = None  # Re-dependent form/turbulent cd0 component (Re^-cd0_re_exp)
    cd0_const: Optional[float] = None    # Re-independent pressure/layer/thickness cd0 component (Re^0)
    x_ac_shift_c: float = 0.0        # Calibrated aerodynamic center shift (synced with calibration.py)
    polhamus_cm_coeff: float = 0.08  # Leading-edge vortex pitch-moment coupling dCm/dCL_vortex
    cm_alpha_dot: float = -0.20      # Unsteady downwash-lag pitch damping derivative
    valid: bool = True         # False for degenerate non-lifting meshes

    def _cd0_floored(self, lam: float, rf: float, co: float, ref_speed_mps: Optional[float] = None) -> "VLMPolar":
        s = lam + rf + co
        if s < 0.008:
            lam, rf, co = ((lam * (0.008 / s), rf * (0.008 / s), co * (0.008 / s)) if s > 1.0e-12 else (0.0, 0.0, 0.008))
            s = 0.008
        spd = self.ref_speed_mps if ref_speed_mps is None else ref_speed_mps
        return replace(self, cd0=s, cd0_lam=lam, cd0_re_form=rf, cd0_const=co, ref_speed_mps=spd)

    def with_speed_rescaled_cd0(self, target_speed_mps: float) -> "VLMPolar":
        v_tgt = max(float(target_speed_mps), 1.0)
        ratio = max(float(self.ref_speed_mps), 1.0) / v_tgt
        re_exp = float(self.cd0_re_exp)
        if self.cd0_lam is not None and self.cd0_re_form is not None and self.cd0_const is not None:
            return self._cd0_floored(float(self.cd0_lam) * math.sqrt(ratio), float(self.cd0_re_form) * (ratio ** re_exp), float(self.cd0_const), ref_speed_mps=v_tgt)
        return replace(self, cd0=max(float(self.cd0) * (ratio ** re_exp), 0.008), ref_speed_mps=v_tgt)

    def with_cd0_delta(self, delta_const: float) -> "VLMPolar":
        d = float(delta_const)
        if self.cd0_lam is not None and self.cd0_re_form is not None and self.cd0_const is not None:
            lam, rf, co = float(self.cd0_lam), float(self.cd0_re_form), max(0.0, float(self.cd0_const) + d)
            s = lam + rf + co
            if s < 0.008:
                co, s = co + (0.008 - s), 0.008
            return replace(self, cd0=s, cd0_lam=lam, cd0_re_form=rf, cd0_const=co)
        return replace(self, cd0=max(float(self.cd0) + d, 0.008), cd0_const=(None if self.cd0_const is None else max(0.0, float(self.cd0_const) + d)))

    def with_cd0_scale(self, mult: float) -> "VLMPolar":
        m = max(float(mult), 0.0)
        if self.cd0_lam is not None and self.cd0_re_form is not None and self.cd0_const is not None:
            return self._cd0_floored(float(self.cd0_lam) * m, float(self.cd0_re_form) * m, float(self.cd0_const) * m)
        return replace(self, cd0=max(float(self.cd0) * m, 0.008), cd0_lam=(None if self.cd0_lam is None else float(self.cd0_lam) * m), cd0_re_form=(None if self.cd0_re_form is None else float(self.cd0_re_form) * m), cd0_const=(None if self.cd0_const is None else float(self.cd0_const) * m))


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


def _triangulate_faces(
    faces: Sequence[object], skip_winglet: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch fan-triangulate faces into (tris[T,3,3], n_vec[T,3], n_mag[T]) without 1D np.cross."""
    tri_list: List[Tuple[Sequence[float], Sequence[float], Sequence[float]]] = []
    for f in faces:
        if skip_winglet and str(getattr(f, "group", "")).startswith("winglet"):
            continue
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3 or len(poly[0]) != 3:
            continue
        v0 = poly[0]
        for k in range(1, len(poly) - 1):
            tri_list.append((v0, poly[k], poly[k + 1]))
    if not tri_list:
        return np.empty((0, 3, 3), dtype=float), np.empty((0, 3), dtype=float), np.empty((0,), dtype=float)
    tris = np.asarray(tri_list, dtype=float)
    e1 = tris[:, 1, :] - tris[:, 0, :]
    e2 = tris[:, 2, :] - tris[:, 0, :]
    n_vec = np.empty_like(e1)
    n_vec[:, 0] = e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1]
    n_vec[:, 1] = e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2]
    n_vec[:, 2] = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    n_mag = np.sqrt(n_vec[:, 0] ** 2 + n_vec[:, 1] ** 2 + n_vec[:, 2] ** 2)
    return tris, n_vec, n_mag


def _estimate_lateral_derivatives_full(
    faces: Sequence[object],
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_span_m: float,
    dihedral_deg: float = 0.0,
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

    zones: dict[str, List[Tuple[np.ndarray, float]]] = {"left": [], "center": [], "right": []}
    tris, n_vecs, n_mags = _triangulate_faces(faces)
    if len(tris) > 0:
        valid_m = 0.5 * n_mags >= 1.0e-6
        nz_abs = np.where(valid_m, np.abs(n_vecs[:, 2]) / np.where(valid_m, n_mags, 1.0), 0.0)
        w_verts = np.clip((nz_abs - 0.55) / 0.25, 0.0, 1.0)
        z_means = np.mean(tris[:, :, 2], axis=1) - float(cg_m[2])
        for idx in np.flatnonzero(valid_m & (w_verts > 1.0e-6)):
            zm = float(z_means[idx])
            key = "left" if zm < -0.01 else ("right" if zm > 0.01 else "center")
            zones[key].append((tris[idx], float(w_verts[idx])))

    sv_total = 0.0
    cy_beta_accum = 0.0
    moment_yaw_arm = 0.0        # sum(cl_alpha_v * Sv * (cg_x - x_v)): positive when behind CG -> cn_beta < 0
    moment_yaw_damp_arm = 0.0   # sum(cl_alpha_v * Sv * (cg_x - x_v)^2): quadratic moment arm for Cn_r
    moment_roll_arm = 0.0       # sum(cl_alpha_v * Sv * (y_v - cg_y)): positive when above CG -> cl_beta < 0

    for zone_name, zone_tris in zones.items():
        if not zone_tris:
            continue
        xs = [float(p[0]) for t, _ in zone_tris for p in t]
        ys = [float(p[1]) for t, _ in zone_tris for p in t]
        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(ys), max(ys)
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
        weight_grid = np.zeros(px_flat.shape, dtype=float)

        for tri, w_vert in zone_tris:
            x0, y0 = float(tri[0, 0]), float(tri[0, 1])
            x1, y1 = float(tri[1, 0]), float(tri[1, 1])
            x2, y2 = float(tri[2, 0]), float(tri[2, 1])
            det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(det) < 1.0e-12:
                continue
            u = ((y1 - y2) * (px_flat - x2) + (x2 - x1) * (py_flat - y2)) / det
            v = ((y2 - y0) * (px_flat - x2) + (x0 - x2) * (py_flat - y2)) / det
            w = 1.0 - u - v
            hit = (u >= -1.0e-6) & (v >= -1.0e-6) & (w >= -1.0e-6)
            if np.any(hit):
                weight_grid[hit] = np.maximum(weight_grid[hit], w_vert)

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
) -> List[VLMPanel]:
    """Sample folded 3D origami faces onto a structured spanwise-chordwise VLM lattice."""
    lifting_tris: List[Tuple[np.ndarray, np.ndarray]] = []
    winglet_tris: dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {"left": [], "right": []}
    all_x: List[float] = []
    all_z: List[float] = []

    tris, n_vecs, n_mags = _triangulate_faces(faces)
    if len(tris) > 0:
        if not np.all(np.isfinite(tris)):
            return []
        valid_m = 0.5 * n_mags >= min_panel_area
        norms = n_vecs / np.where(valid_m, n_mags, 1.0)[:, None]
        flip = norms[:, 1] < 0.0
        norms[flip] = -norms[flip]
        z_center = 0.5 * (float(np.min(tris[:, :, 2])) + float(np.max(tris[:, :, 2])))
        z_means = np.mean(tris[:, :, 2], axis=1) - z_center
        # Per-half-wing area-weighted inboard reference normal prevents high-dihedral (>=25 deg) wings
        # from being misclassified as steep winglets while keeping low-angle winglets unified (ISS-205).
        area_all = 0.5 * n_mags
        is_steep_tip = np.zeros(len(tris), dtype=bool)
        cos_steep_thresh = math.cos(math.radians(25.0))
        abs_z_all = np.abs(z_means)
        for side_mask in (valid_m & (z_means < 0.0), valid_m & (z_means >= 0.0)):
            if not np.any(side_mask):
                continue
            z_max_s = float(np.max(abs_z_all[side_mask]))
            inboard = side_mask & (abs_z_all <= 0.70 * z_max_s) & (np.abs(norms[:, 1]) >= 0.25)
            if not np.any(inboard):
                continue
            n_ref = np.sum(norms[inboard] * area_all[inboard, None], axis=0)
            n_ref_len = float(np.linalg.norm(n_ref))
            if n_ref_len <= 1.0e-12:
                continue
            dot_ref = np.abs(norms @ (n_ref / n_ref_len))
            is_steep_tip |= side_mask & (abs_z_all > max(0.015, 0.70 * z_max_s)) & (dot_ref < cos_steep_thresh)
        for idx in np.flatnonzero(valid_m):
            tri = tris[idx]
            normal = norms[idx]
            z_tri_mean = float(z_means[idx])
            if bool(is_steep_tip[idx]):
                side_key = "left" if z_tri_mean < 0.0 else "right"
                if abs(normal[1]) < 1.0e-3:
                    target_z = -1.0 if side_key == "left" else 1.0
                    if normal[2] * target_z < 0.0:
                        normal = -normal
                winglet_tris[side_key].append((tri, normal))
                continue
            if abs(normal[1]) < 0.25:
                continue
            lifting_tris.append((tri, normal))
            all_x.extend(tri[:, 0].tolist())
            all_z.extend(tri[:, 2].tolist())

    if not lifting_tris or not all_x or not all_z:
        return []

    x_min, x_max = min(all_x), max(all_x)
    z_min, z_max = min(all_z), max(all_z)
    if (z_max - z_min) < 1e-3 or (x_max - x_min) < 1e-3:
        return []

    # Pre-filter valid triangles (preserving relative index order for exact argmax tie-breaking)
    # and precompute barycentric coefficients once.
    tri_arr_all = np.stack([t for t, _ in lifting_tris], axis=0)   # (T, 3, 3)
    norm_arr_all = np.stack([n for _, n in lifting_tris], axis=0)  # (T, 3)
    tx0_a, tz0_a = tri_arr_all[:, 0, 0], tri_arr_all[:, 0, 2]
    tx1_a, tz1_a = tri_arr_all[:, 1, 0], tri_arr_all[:, 1, 2]
    tx2_a, tz2_a = tri_arr_all[:, 2, 0], tri_arr_all[:, 2, 2]
    dets_all = (tz1_a - tz2_a) * (tx0_a - tx2_a) + (tx2_a - tx1_a) * (tz0_a - tz2_a)
    valid_det = np.abs(dets_all) >= 1e-12
    if not np.any(valid_det):
        return []
    tri_arr = tri_arr_all[valid_det]
    norm_arr = norm_arr_all[valid_det]
    inv_dets = 1.0 / dets_all[valid_det]
    tx0, tz0 = tri_arr[:, 0, 0], tri_arr[:, 0, 2]
    tx1, tz1 = tri_arr[:, 1, 0], tri_arr[:, 1, 2]
    tx2, tz2 = tri_arr[:, 2, 0], tri_arr[:, 2, 2]
    ty0, ty1, ty2 = tri_arr[:, 0, 1], tri_arr[:, 1, 1], tri_arr[:, 2, 1]
    c_ux = (tz1 - tz2) * inv_dets
    c_uz = (tx2 - tx1) * inv_dets
    c_vx = (tz2 - tz0) * inv_dets
    c_vz = (tx0 - tx2) * inv_dets

    def _sample_batch(pxs: np.ndarray, pzs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx = pxs[:, None] - tx2[None, :]
        dz_b = pzs[:, None] - tz2[None, :]
        u = dx * c_ux[None, :] + dz_b * c_uz[None, :]
        v = dx * c_vx[None, :] + dz_b * c_vz[None, :]
        w = 1.0 - u - v
        mask = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        has_hit = np.any(mask, axis=1)
        ys = u * ty0[None, :] + v * ty1[None, :] + w * ty2[None, :]
        ys_masked = np.where(mask, ys, -np.inf)
        best_idx = np.argmax(ys_masked, axis=1)
        best_y = ys_masked[np.arange(pxs.size), best_idx]
        best_n = norm_arr[best_idx]
        return has_hit, best_y, best_n

    elevon_rad = math.radians(float(elevon_deg))
    z_edges = np.linspace(z_min, z_max, n_span + 1)
    probe_xs = np.linspace(x_min, x_max, 81)
    dx_probe = probe_xs[:, None] - tx2[None, :]  # (81, T)
    u_x_part = dx_probe * c_ux[None, :]
    v_x_part = dx_probe * c_vx[None, :]

    def _probe_chords_batch(z_vals: np.ndarray) -> List[Optional[Tuple[float, float]]]:
        dz_z = z_vals[:, None] - tz2[None, :]  # (Z, T)
        u = u_x_part[None, :, :] + (dz_z * c_uz[None, :])[:, None, :]
        v = v_x_part[None, :, :] + (dz_z * c_vz[None, :])[:, None, :]
        w = 1.0 - u - v
        hit_any = np.any((u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6), axis=2)  # (Z, 81)
        out: List[Optional[Tuple[float, float]]] = []
        for row_idx in range(z_vals.size):
            hit_xs = probe_xs[hit_any[row_idx]]
            if hit_xs.size < 2:
                out.append(None)
            else:
                out.append((float(hit_xs[-1]), float(hit_xs[0])))
        return out

    z_span = z_max - z_min
    z_edge_probes = z_edges.copy()
    z_edge_probes[0] = z_min + 1.0e-3 * z_span
    z_edge_probes[-1] = z_max - 1.0e-3 * z_span
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])
    all_init_chords = _probe_chords_batch(np.concatenate([z_edge_probes, z_mids]))
    edge_chords = all_init_chords[: n_span + 1]
    mid_chords = list(all_init_chords[n_span + 1 :])

    alt_indices: List[int] = []
    alt_zs: List[float] = []
    for j in range(n_span):
        dz_j = float(z_edges[j + 1] - z_edges[j])
        zm_j = float(z_mids[j])
        mc = mid_chords[j]
        if mc is None or (mc[0] - mc[1]) < 8.0e-3 or abs(zm_j) < 0.25 * dz_j:
            eps_z = max(1.0e-3 * z_span, 0.10 * dz_j)
            alt_indices.append(j)
            alt_zs.extend((zm_j - eps_z, zm_j + eps_z))
    if alt_zs:
        alt_res = _probe_chords_batch(np.asarray(alt_zs, dtype=float))
        for k_alt, j in enumerate(alt_indices):
            cands_j = [c for c in (mid_chords[j], alt_res[2 * k_alt], alt_res[2 * k_alt + 1]) if c is not None]
            if cands_j:
                mid_chords[j] = (max(c[0] for c in cands_j), min(c[1] for c in cands_j))

    panel_specs: List[Tuple[int, float, float, float, float, float, float, float, float, float]] = []
    q_px: List[float] = []
    q_pz: List[float] = []
    for j in range(n_span):
        mc = mid_chords[j]
        if mc is None:
            continue
        x_le_m, x_te_m = mc
        if (x_le_m - x_te_m) < 8.0e-3:
            continue
        za, zb = float(z_edges[j]), float(z_edges[j + 1])
        zm, dz = 0.5 * (za + zb), zb - za
        ec_a, ec_b = edge_chords[j], edge_chords[j + 1]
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

        for ic in range(n_chord):
            xf_a, xb_a = float(x_edges_a[ic]), float(x_edges_a[ic + 1])
            xf_b, xb_b = float(x_edges_b[ic]), float(x_edges_b[ic + 1])
            xf, xb = float(x_edges_m[ic]), float(x_edges_m[ic + 1])
            dc = xf - xb
            if dc < 1.0e-4:
                continue
            x_qc_a = xf_a - 0.25 * (xf_a - xb_a)
            x_qc_b = xf_b - 0.25 * (xf_b - xb_b)
            x_tc = xf - 0.75 * dc
            panel_specs.append((ic, xf, dc, x_qc_a, x_qc_b, x_tc, za, zb, zm, dz))
            q_px.extend((xf - 0.25 * dc, xf - 0.50 * dc, x_tc, x_qc_a, x_qc_b))
            q_pz.extend((zm, zm, zm, za_sample, zb_sample))

    panels: List[VLMPanel] = []
    if panel_specs:
        hits_all, ys_all, ns_all = _sample_batch(np.asarray(q_px, dtype=float), np.asarray(q_pz, dtype=float))
        el_start = 1.0 - max(0.05, min(0.50, float(elevon_chord_fraction)))
        for p_idx, (ic, xf, dc, x_qc_a, x_qc_b, x_tc, za, zb, zm, dz) in enumerate(panel_specs):
            base = 5 * p_idx
            valid_s: List[Tuple[float, np.ndarray]] = [
                (float(ys_all[base + k]), ns_all[base + k])
                for k in (0, 1, 2)
                if hits_all[base + k]
            ]
            if not valid_s:
                eps_z_s = max(1.0e-3 * z_span, 0.10 * dz)
                fb_px = np.array([xf - 0.25 * dc, xf - 0.50 * dc, x_tc, xf - 0.25 * dc, xf - 0.50 * dc, x_tc], dtype=float)
                fb_pz = np.array([zm - eps_z_s] * 3 + [zm + eps_z_s] * 3, dtype=float)
                fb_h, fb_y, fb_n = _sample_batch(fb_px, fb_pz)
                valid_s = [(float(fb_y[k]), fb_n[k]) for k in range(6) if fb_h[k]]
            if not valid_s:
                continue
            yc = float(valid_s[-1][0])
            n_avg = np.mean(np.stack([s[1] for s in valid_s], axis=0), axis=0)
            n_norm = float(np.linalg.norm(n_avg))
            if n_norm < 1.0e-9:
                continue
            normal = (n_avg / n_norm).copy()

            ny_safe = max(abs(float(normal[1])), 0.50)
            dy_dz = -float(normal[2]) / ny_safe
            dy_dx = -float(normal[0]) / ny_safe
            ya = (
                float(ys_all[base + 3])
                if (hits_all[base + 3] and float(np.dot(ns_all[base + 3], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_a - x_tc) + dy_dz * (za - zm))
            )
            yb = (
                float(ys_all[base + 4])
                if (hits_all[base + 4] and float(np.dot(ns_all[base + 4], normal)) >= 0.85)
                else (yc + dy_dx * (x_qc_b - x_tc) + dy_dz * (zb - zm))
            )

            area = dc * dz / ny_safe
            c_lo = float(ic) / float(n_chord)
            c_hi = float(ic + 1) / float(n_chord)
            el_overlap = max(0.0, min(c_hi, 1.0) - max(c_lo, el_start)) / max(c_hi - c_lo, 1.0e-9)
            if abs(elevon_rad) > 1e-6 and el_overlap > 1e-6:
                eff_el = elevon_rad * el_overlap
                ca = math.cos(eff_el)
                sa = math.sin(eff_el)
                nx = normal[0] * ca + normal[1] * sa
                ny = -normal[0] * sa + normal[1] * ca
                normal = np.array([nx, ny, normal[2]], dtype=float)
                normal = normal / max(float(np.linalg.norm(normal)), 1e-9)

            panels.append(
                VLMPanel(
                    bound_a=np.array([x_qc_a, ya, za], dtype=float),
                    bound_b=np.array([x_qc_b, yb, zb], dtype=float),
                    collocation=np.array([x_tc, yc, zm], dtype=float),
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
        polhamus_cm_model: str = "geometry",
        damping_model: str = "vlm_3d",
    ) -> None:
        if polhamus_cm_model not in ("legacy", "geometry"):
            raise ValueError(f"Unsupported polhamus_cm_model={polhamus_cm_model!r}; expected 'legacy' or 'geometry'")
        if damping_model not in ("strip", "vlm_3d"):
            raise ValueError(f"Unsupported damping_model={damping_model!r}; expected 'strip' or 'vlm_3d'")
        self.rho = float(air_density)
        self.nu = float(kinematic_viscosity)
        self.core_eps = float(core_eps)  # Dimensionless fraction of median panel span
        self.tikhonov_reg = float(tikhonov_reg)
        self.backend: ComputeBackend = resolve_backend(device)
        self.calibration: CFDCalibrationProfile = calibration or load_calibration_profile()
        self.polhamus_cm_model = str(polhamus_cm_model)
        self.damping_model = str(damping_model)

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
        P = xp.asarray(pts, dtype=xp.float64)
        A = xp.asarray(a, dtype=xp.float64)
        B = xp.asarray(b, dtype=xp.float64)
        px, py, pz = P[:, 0:1], P[:, 1:2], P[:, 2:3]
        ax, ay, az = A[None, :, 0], A[None, :, 1], A[None, :, 2]
        bx, by, bz = B[None, :, 0], B[None, :, 1], B[None, :, 2]

        w_arr = np.asarray(wake_dir, dtype=float)
        w_norm = max(float(np.linalg.norm(w_arr)), 1.0e-12)
        wx = float(w_arr[0] / w_norm)
        wy = float(w_arr[1] / w_norm)
        wz = float(w_arr[2] / w_norm)
        eps = self._effective_core_eps(a, b)
        eps2 = eps * eps
        inv_4pi = 1.0 / (4.0 * math.pi)

        rbx, rby, rbz = px - bx, py - by, pz - bz
        rax, ray, raz = px - ax, py - ay, pz - az
        rb_norm = xp.sqrt(rbx * rbx + rby * rby + rbz * rbz + eps2)
        ra_norm = xp.sqrt(rax * rax + ray * ray + raz * raz + eps2)

        out = xp.empty((P.shape[0], A.shape[0], 3), dtype=xp.float64)
        if abs(wx + 1.0) <= 1.0e-15 and abs(wy) <= 1.0e-15 and abs(wz) <= 1.0e-15:
            fb = inv_4pi / (rb_norm * (rb_norm + rbx) + eps2)
            fa = inv_4pi / (ra_norm * (ra_norm + rax) + eps2)
            out[:, :, 0] = 0.0
            out[:, :, 1] = fb * rbz - fa * raz
            out[:, :, 2] = fa * ray - fb * rby
            return out

        dot_b = wx * rbx + wy * rby + wz * rbz
        dot_a = wx * rax + wy * ray + wz * raz
        fb = inv_4pi / (rb_norm * (rb_norm - dot_b) + eps2)
        fa = inv_4pi / (ra_norm * (ra_norm - dot_a) + eps2)
        out[:, :, 0] = fb * (wy * rbz - wz * rby) - fa * (wy * raz - wz * ray)
        out[:, :, 1] = fb * (wz * rbx - wx * rbz) - fa * (wz * rax - wx * raz)
        out[:, :, 2] = fb * (wx * rby - wy * rbx) - fa * (wx * ray - wy * rax)
        return out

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
        P = xp.asarray(pts, dtype=xp.float64)
        A = xp.asarray(a, dtype=xp.float64)
        B = xp.asarray(b, dtype=xp.float64)
        px, py, pz = P[:, 0:1], P[:, 1:2], P[:, 2:3]
        ax, ay, az = A[None, :, 0], A[None, :, 1], A[None, :, 2]
        bx, by, bz = B[None, :, 0], B[None, :, 1], B[None, :, 2]
        eps = self._effective_core_eps(a, b)
        eps2 = eps * eps
        inv_4pi = 1.0 / (4.0 * math.pi)

        r1x, r1y, r1z = px - ax, py - ay, pz - az
        r2x, r2y, r2z = px - bx, py - by, pz - bz
        r0x, r0y, r0z = bx - ax, by - ay, bz - az

        cx = r1y * r2z - r1z * r2y
        cy = r1z * r2x - r1x * r2z
        cz = r1x * r2y - r1y * r2x
        r0_sq = r0x * r0x + r0y * r0y + r0z * r0z
        cross_sq = cx * cx + cy * cy + cz * cz + eps2 * r0_sq
        n1 = xp.sqrt(r1x * r1x + r1y * r1y + r1z * r1z + eps2)
        n2 = xp.sqrt(r2x * r2x + r2y * r2y + r2z * r2z + eps2)
        dot_term = (r0x * r1x + r0y * r1y + r0z * r1z) / n1 - (r0x * r2x + r0y * r2y + r0z * r2z) / n2
        scale = (inv_4pi * dot_term) / cross_sq
        if zero_diag and P.shape[0] == A.shape[0]:
            idx = xp.arange(P.shape[0])
            scale[idx, idx] = 0.0
        out = xp.empty((P.shape[0], A.shape[0], 3), dtype=xp.float64)
        out[:, :, 0] = scale * cx
        out[:, :, 1] = scale * cy
        out[:, :, 2] = scale * cz
        return out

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
        """Vectorized (N, N, 3) trailing-vortex velocity influence at bound midpoints (Issue #89)."""
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        mids = 0.5 * (a + b)
        return self.backend.to_numpy(
            self._trailing_wake_tensor_xp(mids, a, b, wake_dir=wake_dir)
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
        if (
            not (math.isfinite(float(ref_area_m2)) and float(ref_area_m2) > 0.0)
            or not (math.isfinite(float(ref_chord_m)) and float(ref_chord_m) > 0.0)
            or (ref_span_m is not None and not (math.isfinite(float(ref_span_m)) and float(ref_span_m) > 0.0))
        ):
            raise ValueError("ref_area_m2, ref_chord_m, and ref_span_m must be finite and positive")
        alpha = math.radians(float(alpha_deg))
        wake_dir = (-1.0, 0.0, 0.0)
        v_solve = float(speed_mps) if float(speed_mps) > 1.0e-6 else 1.0
        v_inf = np.array([-v_solve * math.cos(alpha), v_solve * math.sin(alpha), 0.0], dtype=float)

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

        q_dyn = 0.5 * self.rho * v_solve * v_solve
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
        v_solve = float(speed_mps) if float(speed_mps) > 1.0e-6 else 1.0
        v_inf_all = np.stack((-v_solve * cos_a, v_solve * sin_a, np.zeros(k_alphas, dtype=float)), axis=-1)  # (K, 3)

        rhs_all = -(norms @ v_inf_all.T)  # (N, K)
        try:
            gamma_all = np.linalg.solve(aic_eff, rhs_all)
        except np.linalg.LinAlgError:
            gamma_all, *_ = np.linalg.lstsq(aic_eff, rhs_all, rcond=None)

        if (
            not (math.isfinite(float(ref_area_m2)) and float(ref_area_m2) > 0.0)
            or not (math.isfinite(float(ref_chord_m)) and float(ref_chord_m) > 0.0)
            or (ref_span_m is not None and not (math.isfinite(float(ref_span_m)) and float(ref_span_m) > 0.0))
        ):
            raise ValueError("ref_area_m2, ref_chord_m, and ref_span_m must be finite and positive")
        q_dyn = 0.5 * self.rho * v_solve * v_solve
        s_ref = max(float(ref_area_m2), 1e-12)
        c_ref = max(float(ref_chord_m), 1e-9)
        span_eff = float(ref_span_m) if ref_span_m is not None else max(float(np.max(b[:, 2]) - np.min(a[:, 2])), 1e-9)
        b_ref = max(span_eff, 1e-9)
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
    def _vertical_wetted_area(faces: Sequence[object]) -> float:
        """Deduplicated vertical keel/non-lifting surface projected area per span zone (SSOT with CFD calibration)."""
        vert_zones: dict[str, list[np.ndarray]] = {"center": [], "left": [], "right": []}
        _tris, _ns, _mags = _triangulate_faces(faces, skip_winglet=True)
        if len(_tris) > 0 and np.all(np.isfinite(_tris)):
            _ok_m = _mags > 1.0e-10
            _ny = np.where(_ok_m, np.abs(_ns[:, 1]) / np.where(_ok_m, _mags, 1.0), 1.0)
            _z0 = 0.5 * (float(np.min(_tris[:, :, 2])) + float(np.max(_tris[:, :, 2])))
            _zcs = np.mean(_tris[:, :, 2], axis=1) - _z0
            for _idx in np.flatnonzero(_ok_m & (_ny < 0.25) & (np.abs(_zcs) <= 0.015)):
                vert_zones["center"].append(_tris[_idx])
        vert_wetted = 0.0
        for _ztris in vert_zones.values():
            if not _ztris:
                continue
            _tarr = np.stack(_ztris, axis=0)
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

    def solve_rotational_damping_3d(
        self,
        panels: Sequence[VLMPanel],
        aic: np.ndarray,
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: float,
        ar: float,
    ) -> dict[str, float]:
        """Solve 3D panel-coupled pitch (cm_q) and roll (cl_p) damping via existing AIC plus tailless cm_alpha_dot."""
        u = max(float(speed_mps), 1.0e-3)
        s_ref = max(float(ref_area_m2), 1.0e-5)
        c_ref = max(float(ref_chord_m), 1.0e-4)
        b_ref = max(float(ref_span_m), 1.0e-4)
        cg = np.asarray(cg_m, dtype=float)
        colls = np.stack([p.collocation for p in panels], axis=0) - cg[None, :]
        norms = np.stack([p.normal for p in panels], axis=0)
        a_pts = np.stack([p.bound_a for p in panels], axis=0)
        b_pts = np.stack([p.bound_b for p in panels], axis=0)
        l_vecs = b_pts - a_pts
        arms = 0.5 * (a_pts + b_pts) - cg[None, :]

        # Unit non-dimensional pitch rate q_hat = q*c/(2U) = 1 -> omega = (0, 0, q)
        # Unit non-dimensional roll rate  p_hat = p*b/(2U) = 1 -> omega = (p, 0, 0)
        q_rate = 2.0 * u / c_ref
        p_rate = 2.0 * u / b_ref
        v_rel_q = np.stack((q_rate * colls[:, 1], -q_rate * colls[:, 0], np.zeros(len(panels))), axis=-1)
        v_rel_p = np.stack((np.zeros(len(panels)), p_rate * colls[:, 2], -p_rate * colls[:, 1]), axis=-1)
        rhs_rot = np.column_stack((-np.sum(norms * v_rel_q, axis=-1), -np.sum(norms * v_rel_p, axis=-1)))
        try:
            g_rot = np.linalg.solve(aic, rhs_rot)
        except np.linalg.LinAlgError:
            g_rot, *_ = np.linalg.lstsq(aic, rhs_rot, rcond=None)

        v_inf0 = np.array([-u, 0.0, 0.0], dtype=float)
        vxl = np.cross(v_inf0[None, :], l_vecs)
        q_dyn = 0.5 * self.rho * u * u
        f_q = (self.rho * g_rot[:, 0])[:, None] * vxl
        f_p = (self.rho * g_rot[:, 1])[:, None] * vxl
        m_q = np.sum(np.cross(arms, f_q), axis=0)
        m_p = np.sum(np.cross(arms, f_p), axis=0)

        ar_safe = max(float(ar), 0.2)
        cl_scale = low_ar_cl_scale(ar_safe, self.calibration.low_ar_cl_alpha_blend)
        cm_q_raw = (float(m_q[2]) / (q_dyn * s_ref * c_ref)) * cl_scale
        cl_p_raw = (float(m_p[0]) / (q_dyn * s_ref * b_ref)) * cl_scale
        cm_q_val = float(np.clip(cm_q_raw * (abs(self.calibration.cm_q_base) / 0.95), -1.5, -0.02))
        cl_p_val = float(np.clip(cl_p_raw * (abs(self.calibration.cl_p_base) / 0.50), -0.80, -0.02))
        # Potential-flow non-circulatory apparent-mass plunge-acceleration moment (Jones/Theodorsen):
        # C_L_alpha_dot_nc = pi * AR / sqrt(AR^2 + 4) matches both 2D (pi) and slender-wing (pi*AR/2) limits.
        areas = np.array([p.area for p in panels], dtype=float)
        chords = np.array([p.chord for p in panels], dtype=float)
        # Panel geometric mid-chord sits 0.25*chord behind the quarter-chord bound vortex (in +X forward coords)
        x_mid_rel = arms[:, 0] - 0.25 * chords
        ny_sq = norms[:, 1] ** 2
        x_arm_nc = float(np.sum(areas * ny_sq * x_mid_rel)) / max(s_ref * c_ref, 1.0e-7)
        cl_adot_nc = math.pi * ar_safe / math.sqrt(ar_safe * ar_safe + 4.0)
        cm_adot_val = float(np.clip(cl_adot_nc * x_arm_nc, -0.50, 0.20))
        return {"cm_q": cm_q_val, "cl_p": cl_p_val, "cm_alpha_dot": cm_adot_val}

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
        def _make_invalid_polars(n_panels: int = 0) -> List[VLMPolar]:
            s_safe = float(ref_area_m2) if (math.isfinite(float(ref_area_m2)) and float(ref_area_m2) > 0.0) else 1e-4
            c_safe = float(ref_chord_m) if (math.isfinite(float(ref_chord_m)) and float(ref_chord_m) > 0.0) else 1e-3
            b_safe = float(ref_span_m) if (math.isfinite(float(ref_span_m)) and float(ref_span_m) > 0.0) else 1e-3
            d_safe = float(dihedral_deg) if math.isfinite(float(dihedral_deg)) else 0.0
            e_safe = float(elevon_deg) if math.isfinite(float(elevon_deg)) else 0.0
            return [
                VLMPolar(
                    cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0,
                    cd0=0.4, induced_k=1.0, cl_max=0.0,
                    stall_alpha_deg=10.0, panel_count=n_panels,
                    ref_area_m2=max(s_safe, 1e-4), ref_chord_m=max(c_safe, 1e-3), ref_span_m=max(b_safe, 1e-3),
                    static_margin_norm=0.0, dihedral_deg=d_safe,
                    elevon_deg=e_safe,
                    ref_speed_mps=float(spd) if (math.isfinite(float(spd)) and float(spd) > 0.0) else 0.0,
                    valid=False,
                )
                for spd in speeds
            ]

        if (
            not speeds
            or not all(math.isfinite(float(spd)) and float(spd) > 0.0 for spd in speeds)
            or len(cg_m) != 3
            or not all(math.isfinite(float(v)) for v in cg_m)
            or not (math.isfinite(float(ref_area_m2)) and float(ref_area_m2) > 0.0)
            or not (math.isfinite(float(ref_chord_m)) and float(ref_chord_m) > 0.0)
            or not (math.isfinite(float(ref_span_m)) and float(ref_span_m) > 0.0)
            or not (math.isfinite(float(elevon_deg)) and math.isfinite(float(dihedral_deg)) and math.isfinite(float(nose_thickness_m)))
        ):
            return _make_invalid_polars(0)

        panels = extract_vlm_panels_from_faces(
            faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord
        )
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        b_ref = max(float(ref_span_m), 1e-3)
        ar = (b_ref * b_ref) / s_ref

        cal = self.calibration
        vert_wetted = self._vertical_wetted_area(faces)
        wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 4.5) if panels else 2.0
        cd0_thick = 0.20 * max(0.0, (float(nose_thickness_m) - 0.0020) / c_ref)

        def _cd0_components_for_speed(spd: float) -> Tuple[float, float, float, float]:
            re = max(float(spd) * c_ref / self.nu, 1.0e3)
            cf_lam = 1.328 / math.sqrt(re)
            re_ratio = max(cal.cd0_re_ref / re, 0.25) ** cal.cd0_re_exp
            cd0_lam = 2.0 * cf_lam * wet_ratio
            cd0_re_form = cal.cd0_form_offset * re_ratio
            cd0_const = cal.cd0_layer_drag * max(0, int(layer_count) - 2) + cd0_thick
            return max(cd0_lam + cd0_re_form + cd0_const, 0.008), cd0_lam, cd0_re_form, cd0_const

        def _cd0_for_speed(spd: float) -> float:
            return _cd0_components_for_speed(spd)[0]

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
        alphas_rad_list = [math.radians(a) for a in alphas_deg]
        speed_ref = float(speeds[0])
        norms = np.stack([p.normal for p in panels], axis=0)
        v_infs = np.array([[-speed_ref * math.cos(a), speed_ref * math.sin(a), 0.0] for a in alphas_rad_list], dtype=float)
        rhs_4 = -(norms @ v_infs.T)
        try:
            gammas = np.linalg.solve(aic, rhs_4)
        except np.linalg.LinAlgError:
            gammas, *_ = np.linalg.lstsq(aic, rhs_4, rcond=None)

        a_pts = np.stack([p.bound_a for p in panels], axis=0)
        b_pts = np.stack([p.bound_b for p in panels], axis=0)
        l_vecs = b_pts - a_pts
        mids = 0.5 * (a_pts + b_pts)
        arms = mids - np.asarray(cg_m, dtype=float)[None, :]
        q_dyn = 0.5 * self.rho * speed_ref * speed_ref
        ar_eff = max((b_ref * b_ref) / s_ref, 0.2)

        # Precompute alpha-independent Trefftz-plane influence matrix T (N x N) once
        a_e1, a_e2, b_e1, b_e2 = a_pts[:, 1], a_pts[:, 2], b_pts[:, 1], b_pts[:, 2]
        ds_e1, ds_e2 = b_e1 - a_e1, b_e2 - a_e2
        eps_t2 = (0.25 * self._effective_core_eps(a_pts, b_pts)) ** 2
        gl_offset = 0.5 / math.sqrt(3.0)
        t_mat = np.zeros((len(panels), len(panels)), dtype=float)
        for xi in (0.5 - gl_offset, 0.5 + gl_offset):
            q_e1, q_e2 = a_e1 + xi * ds_e1, a_e2 + xi * ds_e2
            d_b1, d_b2 = q_e1[:, None] - b_e1[None, :], q_e2[:, None] - b_e2[None, :]
            r_b2 = d_b1 * d_b1 + d_b2 * d_b2 + eps_t2
            d_a1, d_a2 = q_e1[:, None] - a_e1[None, :], q_e2[:, None] - a_e2[None, :]
            r_a2 = d_a1 * d_a1 + d_a2 * d_a2 + eps_t2
            t_mat += (0.5 / (2.0 * math.pi)) * (
                ((d_b2 / r_b2) - (d_a2 / r_a2)) * ds_e2[:, None]
                - ((-d_b1 / r_b2) + (d_a1 / r_a2)) * ds_e1[:, None]
            )
        trefftz_drags = -0.5 * self.rho * np.sum(gammas * (t_mat @ gammas), axis=0)

        cls, cdis, cms, rolls, yaws = [], [], [], [], []
        v_ind_4 = np.einsum("ijk,jm->mik", wake_mat, gammas)
        for m_idx, alpha in enumerate(alphas_rad_list):
            v_eff = v_infs[m_idx][None, :] + v_ind_4[m_idx]
            f_panels = (self.rho * gammas[:, m_idx])[:, None] * np.cross(v_eff, l_vecs)
            total_force = np.sum(f_panels, axis=0)
            total_moment = np.sum(np.cross(arms, f_panels), axis=0)
            lift_dir = np.array([math.sin(alpha), math.cos(alpha), 0.0], dtype=float)
            drag_dir = np.array([-math.cos(alpha), math.sin(alpha), 0.0], dtype=float)
            cl = float(np.dot(total_force, lift_dir)) / (q_dyn * s_ref)
            cdi_t = float(trefftz_drags[m_idx]) / (q_dyn * s_ref)
            cdi = cdi_t if (math.isfinite(cdi_t) and cdi_t > 0.0) else max(float(np.dot(total_force, drag_dir)) / (q_dyn * s_ref), (cl * cl) / (math.pi * ar_eff), 0.0)
            cls.append(cl)
            cdis.append(cdi)
            cms.append(float(total_moment[2]) / (q_dyn * s_ref * c_ref))
            rolls.append(float(total_moment[0]) / (q_dyn * s_ref * b_ref))
            yaws.append(float(total_moment[1]) / (q_dyn * s_ref * b_ref))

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
            faces=faces, cg_m=cg_m, ref_area_m2=s_ref, ref_span_m=b_ref, dihedral_deg=dihedral_deg
        )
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
        if self.damping_model == "vlm_3d":
            d3 = self.solve_rotational_damping_3d(panels, aic, speed_ref, cg_m, s_ref, c_ref, b_ref, ar_safe)
            cm_q_geom = d3["cm_q"]
            cm_alpha_dot_geom = d3["cm_alpha_dot"]
            cl_p_geom = d3["cl_p"]
        else:
            cm_q_strip = -2.0 * cl_alpha * (x_arm_sq / max(s_ref * c_ref * c_ref, 1.0e-7))
            cm_q_geom = float(np.clip(cm_q_strip * (abs(cal.cm_q_base) / 0.95) - 0.05, -1.5, -0.08))
            cm_alpha_dot_geom = float(np.clip(0.35 * cm_q_geom, -0.50, -0.04))
            cl_p_strip = -2.0 * cl_alpha * (z_arm_sq / max(s_ref * b_ref * b_ref, 1.0e-7))
            cl_p_geom = float(np.clip(cl_p_strip * (abs(cal.cl_p_base) / 0.50) - 0.02, -0.80, -0.06))
        # Geometry-derived Polhamus leading-edge vortex pitch-moment arm (x_le_vortex - x_ac) / c_ref
        lift_panels = [p for p in panels if abs(float(p.normal[1])) > 0.5]
        if lift_panels:
            dz_vals = [max(abs(float(p.bound_b[2]) - float(p.bound_a[2])), 1.0e-4) for p in lift_panels]
            z_bin = max(0.5 * float(np.median(dz_vals)), 1.0e-4)
            le_strips: dict[int, tuple[float, float]] = {}
            for p, dz in zip(lift_panels, dz_vals):
                # True panel leading edge = bound-vortex (1/4-chord) + 0.25 * chord (grid-resolution invariant)
                x_le = 0.5 * (float(p.bound_a[0]) + float(p.bound_b[0])) + 0.25 * float(p.chord)
                zm = 0.5 * (float(p.bound_a[2]) + float(p.bound_b[2]))
                z_key = int(round(zm / z_bin))
                if z_key not in le_strips or x_le > le_strips[z_key][0]:
                    le_strips[z_key] = (x_le, dz)
            le_w_sum = sum(w for _, w in le_strips.values())
            x_le_vortex = sum(x * w for x, w in le_strips.values()) / max(le_w_sum, 1.0e-9)
            x_ac_attached = cg_x_val + (cm_alpha / max(cl_alpha, 0.2)) * c_ref
            polhamus_cm_geom = float(
                np.clip((x_le_vortex - x_ac_attached) / max(c_ref, 1.0e-4), -0.15, 0.25)
            )
        else:
            polhamus_cm_geom = 0.08
        cl_roll0_val, cn_yaw0_val = float(np.mean(rolls)), float(np.mean(yaws))
        if not all(
            math.isfinite(float(v))
            for v in (
                cl0_cal, cl_alpha, cm0_cal, cm_alpha, induced_k, cl_max,
                stall_alpha_deg, cl_roll0_val, cn_yaw0_val, cn_beta, cy_beta,
                cl_beta, cm_q_geom, cl_p_geom, cm_alpha_dot_geom, polhamus_cm_geom,
            )
        ):
            return _make_invalid_polars(len(panels))
        cn_r_base_scale = abs(cal.cn_r_base) / 0.22
        out_polars: List[VLMPolar] = []
        for spd in speeds:
            cd0_s, cd0_lam_s, cd0_rf_s, cd0_const_s = _cd0_components_for_speed(spd)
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
                    cd0_lam=float(cd0_lam_s), cd0_re_form=float(cd0_rf_s), cd0_const=float(cd0_const_s),
                    x_ac_shift_c=float(cal.x_ac_shift_c), polhamus_cm_coeff=(polhamus_cm_geom if self.polhamus_cm_model == "geometry" else 0.08),
                    cm_alpha_dot=float(cm_alpha_dot_geom), valid=True,
                )
            )
        return out_polars
