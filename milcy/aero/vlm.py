"""3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver for folded origami.

Coordinate convention matches ``milcy.origami.domain.FoldedFace.poly3d``:
  - +X : forward (nose direction)
  - +Y : up (lift direction)
  - +Z : spanwise (symmetric wingspan)

AIC and trailing-wake matrices are built with fully vectorized (N, N, 3) tensor
broadcasting on NumPy (CPU) or CuPy (CUDA GPU) via ``milcy.aero.backend``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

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
    cm_q: float = -0.95              # Pitch damping derivative (strip-theory scaled baseline)
    cl_p: float = -0.50              # Roll damping derivative (strip-theory scaled baseline)
    cn_r: float = -0.22              # Yaw damping derivative (strip-theory scaled baseline)
    cd0_ref_speed_mps: float = 8.0   # Reference airspeed at which cd0 was evaluated (prevents Re double-counting)
    cd0_re_exp: float = 0.35         # Reynolds scaling exponent for dynamic cd0 in 6DoF
    x_ac_shift_c: float = 0.0        # Calibrated aerodynamic-center shift (%MAC) applied to vortex lift Cm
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


def estimate_lateral_derivatives_from_faces(
    faces: Sequence[object],
    cg_m: Tuple[float, float, float],
    ref_area_m2: float,
    ref_span_m: float,
    dihedral_deg: float = 0.0,
) -> Tuple[float, float, float]:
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
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        v0 = arr[0]
        for k in range(1, len(arr) - 1):
            tri = np.vstack([v0, arr[k], arr[k + 1]])
            n_vec = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n_mag = float(np.linalg.norm(n_vec))
            if 0.5 * n_mag < 1.0e-6:
                continue
            nz_abs = abs(float(n_vec[2])) / n_mag
            if nz_abs < 0.25:
                continue
            z_mean = float(np.mean(tri[:, 2]))
            key = "left" if z_mean < -0.01 else ("right" if z_mean > 0.01 else "center")
            zones[key].append((tri, nz_abs))

    sv_total = 0.0
    cy_beta_accum = 0.0
    moment_yaw_arm = 0.0   # sum(cl_alpha_v * Sv * (cg_x - x_v)): positive when behind CG -> cn_beta < 0
    moment_roll_arm = 0.0  # sum(cl_alpha_v * Sv * (y_v - cg_y)): positive when above CG -> cl_beta < 0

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
        covered = np.zeros(px_flat.shape, dtype=bool)

        for tri, _ in zone_tris:
            x0, y0 = float(tri[0, 0]), float(tri[0, 1])
            x1, y1 = float(tri[1, 0]), float(tri[1, 1])
            x2, y2 = float(tri[2, 0]), float(tri[2, 1])
            det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(det) < 1.0e-12:
                continue
            u = ((y1 - y2) * (px_flat - x2) + (x2 - x1) * (py_flat - y2)) / det
            v = ((y2 - y0) * (px_flat - x2) + (x0 - x2) * (py_flat - y2)) / det
            w = 1.0 - u - v
            covered |= (u >= -1.0e-6) & (v >= -1.0e-6) & (w >= -1.0e-6)

        n_cov = int(np.count_nonzero(covered))
        if n_cov == 0:
            continue
        cell_area = dx * dy
        cov_x = px_flat[covered]
        cov_y = py_flat[covered]
        zone_sv = n_cov * cell_area
        sv_total += zone_sv
        # Compute AR-scaled lift-curve slope for this vertical zone (Helmbold low-AR formula)
        h_v = max(float(np.max(cov_y) - np.min(cov_y)), 1.0e-3)
        ar_v_raw = (h_v * h_v) / max(zone_sv, 1.0e-6)
        ar_v_eff = ar_v_raw * (1.6 if zone_name != "center" else 1.0)
        cl_alpha_zone = (2.0 * math.pi * ar_v_eff) / (2.0 + math.sqrt(4.0 + ar_v_eff * ar_v_eff))
        cl_alpha_zone = max(0.15, min(2.4, cl_alpha_zone))
        # Balanced forward/aft thin-plate weighting so a CG-centered keel is not artificially yaw-stable
        arm_x = cg_x - cov_x
        eta_cells = np.where(arm_x >= 0.0, 0.85, 0.65)
        moment_yaw_arm += cl_alpha_zone * float(np.sum(eta_cells * arm_x)) * cell_area
        moment_roll_arm += cl_alpha_zone * float(np.sum(cov_y - cg_y)) * cell_area
        cy_beta_accum += cl_alpha_zone * zone_sv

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
    return cn_beta, cy_beta, cl_beta


def extract_vlm_panels_from_faces(
    faces: Sequence[object],
    elevon_deg: float = 0.0,
    n_span: int = 8,
    n_chord: int = 4,
    min_panel_area: float = 1.0e-5,
) -> List[VLMPanel]:
    """Sample folded 3D origami faces onto a structured spanwise-chordwise VLM lattice."""
    lifting_tris: List[Tuple[np.ndarray, np.ndarray]] = []
    all_x: List[float] = []
    all_z: List[float] = []

    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        v0 = arr[0]
        for k in range(1, len(arr) - 1):
            tri = np.vstack([v0, arr[k], arr[k + 1]])
            n_vec = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            n_mag = float(np.linalg.norm(n_vec))
            if 0.5 * n_mag < min_panel_area:
                continue
            normal = n_vec / n_mag
            if abs(normal[1]) < 0.25:
                continue
            if normal[1] < 0.0:
                normal = -normal
            lifting_tris.append((tri, normal))
            all_x.extend(tri[:, 0].tolist())
            all_z.extend(tri[:, 2].tolist())

    if not lifting_tris or not all_x or not all_z:
        return []

    x_min, x_max = min(all_x), max(all_x)
    z_min, z_max = min(all_z), max(all_z)
    if (z_max - z_min) < 1e-3 or (x_max - x_min) < 1e-3:
        return []

    # Pre-pack triangle X-Z bounds for fast vectorized point-in-triangle filtering
    tri_arr = np.stack([t for t, _ in lifting_tris], axis=0)   # (T, 3, 3)
    norm_arr = np.stack([n for _, n in lifting_tris], axis=0)  # (T, 3)
    tx0, tz0 = tri_arr[:, 0, 0], tri_arr[:, 0, 2]
    tx1, tz1 = tri_arr[:, 1, 0], tri_arr[:, 1, 2]
    tx2, tz2 = tri_arr[:, 2, 0], tri_arr[:, 2, 2]
    ty0, ty1, ty2 = tri_arr[:, 0, 1], tri_arr[:, 1, 1], tri_arr[:, 2, 1]
    dets = (tz1 - tz2) * (tx0 - tx2) + (tx2 - tx1) * (tz0 - tz2)
    valid_det = np.abs(dets) >= 1e-12
    safe_dets = np.where(valid_det, dets, 1.0)

    def sample_surface(px: float, pz: float) -> Optional[Tuple[float, np.ndarray]]:
        u = ((tz1 - tz2) * (px - tx2) + (tx2 - tx1) * (pz - tz2)) / safe_dets
        v = ((tz2 - tz0) * (px - tx2) + (tx0 - tx2) * (pz - tz2)) / safe_dets
        w = 1.0 - u - v
        mask = valid_det & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6)
        if not np.any(mask):
            return None
        ys = u * ty0 + v * ty1 + w * ty2
        idxs = np.nonzero(mask)[0]
        best = idxs[int(np.argmax(ys[idxs]))]
        return float(ys[best]), norm_arr[best]

    elevon_rad = math.radians(float(elevon_deg))
    z_edges = np.linspace(z_min, z_max, n_span + 1)
    probe_xs = np.linspace(x_min, x_max, 81)

    panels: List[VLMPanel] = []
    for j in range(n_span):
        za = float(z_edges[j])
        zb = float(z_edges[j + 1])
        zm = 0.5 * (za + zb)
        dz = zb - za

        # Vectorized probe across all 41 X points along strip midpoint zm
        px = probe_xs[:, None]
        u = ((tz1 - tz2)[None, :] * (px - tx2[None, :]) + (tx2 - tx1)[None, :] * (zm - tz2[None, :])) / safe_dets[None, :]
        v = ((tz2 - tz0)[None, :] * (px - tx2[None, :]) + (tx0 - tx2)[None, :] * (zm - tz2[None, :])) / safe_dets[None, :]
        w = 1.0 - u - v
        hit_any = np.any(valid_det[None, :] & (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6), axis=1)
        hit_xs = probe_xs[hit_any]
        if hit_xs.size < 2:
            continue
        x_te = float(hit_xs[0])
        x_le = float(hit_xs[-1])
        strip_chord = x_le - x_te
        if strip_chord < 8.0e-3:
            continue

        x_edges = np.linspace(x_le, x_te, n_chord + 1)
        for ic in range(n_chord):
            xf = float(x_edges[ic])
            xb = float(x_edges[ic + 1])
            dc = xf - xb
            x_qc = xf - 0.25 * dc
            x_tc = xf - 0.75 * dc

            # 3-point chordwise anti-aliased surface sampling so coarse (8x4) and fine (12x6)
            # lattices converge smoothly across sharp origami fold creases without aliasing jumps.
            s_pts = [
                sample_surface(xf - 0.25 * dc, zm),
                sample_surface(xf - 0.50 * dc, zm),
                sample_surface(x_tc, zm),
            ]
            valid_s = [s for s in s_pts if s is not None]
            if not valid_s:
                continue
            yc = float(valid_s[-1][0])
            n_avg = np.mean(np.stack([s[1] for s in valid_s], axis=0), axis=0)
            n_norm = float(np.linalg.norm(n_avg))
            if n_norm < 1.0e-9:
                continue
            normal = (n_avg / n_norm).copy()

            ny_safe = max(abs(float(normal[1])), 0.25)
            dy_dz = -float(normal[2]) / ny_safe
            dy_dx = -float(normal[0]) / ny_safe
            y_qc_mid = yc + dy_dx * (x_qc - x_tc)
            ya = y_qc_mid + dy_dz * (za - zm)
            yb = y_qc_mid + dy_dz * (zb - zm)

            if abs(elevon_rad) > 1e-6 and ic == n_chord - 1:
                ca = math.cos(elevon_rad)
                sa = math.sin(elevon_rad)
                nx = normal[0] * ca + normal[1] * sa
                ny = -normal[0] * sa + normal[1] * ca
                normal = np.array([nx, ny, normal[2]], dtype=float)
                normal = normal / max(float(np.linalg.norm(normal)), 1e-9)

            bound_a = np.array([x_qc, ya, za], dtype=float)
            bound_b = np.array([x_qc, yb, zb], dtype=float)
            colloc = np.array([x_tc, yc, zm], dtype=float)
            width_3d = float(np.linalg.norm(bound_b - bound_a))
            area = dc * max(width_3d, dz)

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

    return panels


class VLMSolver:
    """Vectorized 3D Horseshoe VLM solver supporting NumPy (CPU) and CuPy (CUDA GPU)."""

    def __init__(
        self,
        air_density: float = 1.225,
        kinematic_viscosity: float = 1.5e-5,
        core_eps: float = 2.5e-3,
        tikhonov_reg: float = 1.0e-4,
        device: str = "auto",
        calibration: Optional[CFDCalibrationProfile] = None,
    ) -> None:
        self.rho = float(air_density)
        self.nu = float(kinematic_viscosity)
        self.core_eps = float(core_eps)
        self.tikhonov_reg = float(tikhonov_reg)
        self.backend: ComputeBackend = resolve_backend(device)
        self.calibration: CFDCalibrationProfile = calibration or load_calibration_profile()

    def _trailing_wake_tensor(self, pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Vectorized (M, N, 3) trailing-vortex induced velocity tensor on active backend."""
        xp = self.backend.xp
        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]  # (M, 1, 3)
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]    # (1, N, 3)
        wake = xp.asarray([-1.0, 0.0, 0.0], dtype=xp.float64)[None, None, :]
        eps2 = self.core_eps * self.core_eps

        def _semi_inf(origin):
            r = P - origin
            r_norm = xp.sqrt(xp.sum(r * r, axis=-1, keepdims=True) + eps2)
            cross = xp.cross(wake, r)
            dot_wr = xp.sum(wake * r, axis=-1, keepdims=True)
            denom = r_norm * (r_norm - dot_wr) + eps2
            return cross / (4.0 * math.pi * denom)

        v_wake = _semi_inf(B) - _semi_inf(A)
        return self.backend.to_numpy(v_wake)

    def _build_aic(self, panels: Sequence[VLMPanel]) -> np.ndarray:
        """Vectorized Aerodynamic Influence Coefficient matrix A_ij = V_ind(j -> i) . n_i."""
        xp = self.backend.xp
        n = len(panels)
        pts = np.stack([p.collocation for p in panels], axis=0)
        norms = np.stack([p.normal for p in panels], axis=0)
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)

        P = xp.asarray(pts, dtype=xp.float64)[:, None, :]     # (N, 1, 3)
        N_vec = xp.asarray(norms, dtype=xp.float64)[:, None, :]
        A = xp.asarray(a, dtype=xp.float64)[None, :, :]       # (1, N, 3)
        B = xp.asarray(b, dtype=xp.float64)[None, :, :]
        eps2 = self.core_eps * self.core_eps

        # Finite bound vortex segment a -> b
        r1 = P - A
        r2 = P - B
        r0 = B - A
        cross = xp.cross(r1, r2)
        r0_sq = xp.sum(r0 * r0, axis=-1, keepdims=True)
        cross_sq = xp.sum(cross * cross, axis=-1, keepdims=True) + eps2 * r0_sq
        n1 = xp.sqrt(xp.sum(r1 * r1, axis=-1, keepdims=True) + eps2)
        n2 = xp.sqrt(xp.sum(r2 * r2, axis=-1, keepdims=True) + eps2)
        dot_term = xp.sum(r0 * r1, axis=-1, keepdims=True) / n1 - xp.sum(r0 * r2, axis=-1, keepdims=True) / n2
        v_bound = (dot_term / (4.0 * math.pi * cross_sq)) * cross

        # Semi-infinite trailing legs along -X
        wake = xp.asarray([-1.0, 0.0, 0.0], dtype=xp.float64)[None, None, :]

        def _semi_inf(origin):
            r = P - origin
            r_norm = xp.sqrt(xp.sum(r * r, axis=-1, keepdims=True) + eps2)
            cr = xp.cross(wake, r)
            denom = r_norm * (r_norm - xp.sum(wake * r, axis=-1, keepdims=True)) + eps2
            return cr / (4.0 * math.pi * denom)

        v_tot = v_bound + _semi_inf(B) - _semi_inf(A)
        aic = xp.sum(v_tot * N_vec, axis=-1)
        diag_scale = xp.maximum(xp.mean(xp.abs(xp.diag(aic))), 1.0)
        aic = aic - xp.eye(n, dtype=xp.float64) * (self.tikhonov_reg * diag_scale)
        return self.backend.to_numpy(aic)

    def _build_wake_matrix(self, panels: Sequence[VLMPanel]) -> np.ndarray:
        """Vectorized (N, N, 3) trailing-vortex velocity influence at bound-vortex midpoints."""
        a = np.stack([p.bound_a for p in panels], axis=0)
        b = np.stack([p.bound_b for p in panels], axis=0)
        mids = 0.5 * (a + b)
        return self._trailing_wake_tensor(mids, a, b)

    def solve_alpha(
        self,
        panels: Sequence[VLMPanel],
        aic: np.ndarray,
        alpha_deg: float,
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
        ref_span_m: Optional[float] = None,
        wake_mat: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Solve panel circulations at a single alpha; return (CL, CDi, Cm, Cl_roll, Cn_yaw)."""
        alpha = math.radians(float(alpha_deg))
        v_inf = np.array([-speed_mps * math.cos(alpha), speed_mps * math.sin(alpha), 0.0], dtype=float)

        norms = np.stack([p.normal for p in panels], axis=0)
        rhs = -(norms @ v_inf)
        try:
            gamma = np.linalg.solve(aic, rhs)
        except np.linalg.LinAlgError:
            gamma, *_ = np.linalg.lstsq(aic, rhs, rcond=None)

        if wake_mat is None:
            wake_mat = self._build_wake_matrix(panels)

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
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        span_eff = float(ref_span_m) if ref_span_m is not None else max(float(np.max(b[:, 2]) - np.min(a[:, 2])), 1e-3)
        b_ref = max(span_eff, 1e-3)

        cl = float(np.dot(total_force, lift_dir)) / (q_dyn * s_ref)
        drag_raw = float(np.dot(total_force, drag_dir)) / (q_dyn * s_ref)
        ar_eff = max((b_ref * b_ref) / s_ref, 0.2)
        cdi = max(drag_raw, (cl * cl) / (math.pi * ar_eff), 0.0)

        cl_roll = float(total_moment[0]) / (q_dyn * s_ref * b_ref)
        cn_yaw = float(total_moment[1]) / (q_dyn * s_ref * b_ref)
        cm = float(total_moment[2]) / (q_dyn * s_ref * c_ref)
        return float(cl), float(cdi), float(cm), float(cl_roll), float(cn_yaw)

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
    ) -> VLMPolar:
        """Compute a complete aerodynamic polar directly from folded 3D origami faces."""
        panels = extract_vlm_panels_from_faces(
            faces, elevon_deg=elevon_deg, n_span=n_span, n_chord=n_chord
        )
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        b_ref = max(float(ref_span_m), 1e-3)
        ar = (b_ref * b_ref) / s_ref

        cal = self.calibration
        re = max(speed_mps * c_ref / self.nu, 1.0e3)
        cf_lam = 1.328 / math.sqrt(re)
        # Include vertical keel/winglet wetted area so vertical surfaces pay real skin-friction drag
        vert_area = 0.0
        for _f in faces:
            _poly = getattr(_f, "poly3d", None)
            if not _poly or len(_poly) < 3:
                continue
            _arr = np.asarray(_poly, dtype=float)
            if _arr.ndim != 2 or _arr.shape[1] != 3:
                continue
            _v0 = _arr[0]
            for _k in range(1, len(_arr) - 1):
                _n = np.cross(_arr[_k] - _v0, _arr[_k + 1] - _v0)
                _mag = float(np.linalg.norm(_n))
                if _mag > 1.0e-10 and abs(_n[1] / _mag) < 0.25:
                    vert_area += 0.5 * _mag
        vert_wetted = min(vert_area, 0.5 * s_ref)
        wet_ratio = min(max((sum(p.area for p in panels) + vert_wetted) / s_ref, 1.0), 3.5) if panels else 2.0
        re_ratio = max(cal.cd0_re_ref / re, 0.25) ** cal.cd0_re_exp
        cd0_form = cal.cd0_form_offset * re_ratio + cal.cd0_layer_drag * max(0, int(layer_count) - 2)
        cd0 = max(2.0 * cf_lam * wet_ratio + cd0_form, 0.018)

        if len(panels) < 2:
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
                cd0_ref_speed_mps=float(speed_mps),
                cd0_re_exp=float(cal.cd0_re_exp),
                x_ac_shift_c=float(cal.x_ac_shift_c),
                valid=False,
            )

        aic = self._build_aic(panels)
        wake_mat = self._build_wake_matrix(panels)
        alphas_deg = [-2.0, 2.0, 6.0, 10.0]
        cls: List[float] = []
        cdis: List[float] = []
        cms: List[float] = []
        rolls: List[float] = []
        yaws: List[float] = []
        for a in alphas_deg:
            cl, cdi, cm, clr, cny = self.solve_alpha(
                panels, aic, a, speed_mps, cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wake_mat
            )
            cls.append(cl)
            cdis.append(cdi)
            cms.append(cm)
            rolls.append(clr)
            yaws.append(cny)

        alphas_rad = np.radians(alphas_deg)
        cl_slope, cl0 = np.polyfit(alphas_rad, cls, 1)
        cm_slope, cm0 = np.polyfit(alphas_rad, cms, 1)

        # Low-AR viscous correction (eliminates +16..+26% linear VLM overprediction at AR 0.5-0.9)
        ar_safe = max(ar, 0.2)
        low_ar_ratio = 1.0 / (1.0 + 0.34 / (1.0 + (ar_safe / 0.85) ** 2))
        cl_scale = (1.0 - cal.low_ar_cl_alpha_blend) + cal.low_ar_cl_alpha_blend * low_ar_ratio

        cl_alpha = float(np.clip(cl_slope * cl_scale, 0.3, 2.0 * math.pi))
        cl0_cal = float(cl0) * cl_scale + float(cal.cl0_bias)
        cm_alpha = float(np.clip(cm_slope * cl_scale + cal.x_ac_shift_c * cl_alpha, -3.0, 1.0))
        cm0_cal = float(cm0) * cl_scale + cal.cm0_bias + cal.x_ac_shift_c * cl0_cal

        cl_sq = np.array([c * c for c in cls], dtype=float)
        denom = float(np.dot(cl_sq, cl_sq))
        e_cap = max(0.45, min(0.95, float(cal.oswald_efficiency_cap)))
        k_fit = float(np.dot(cl_sq, cdis) / denom) if denom > 1e-8 else 1.0 / (math.pi * 0.75 * ar_safe)
        induced_k = max(k_fit, 1.0 / (math.pi * e_cap * ar_safe))

        sm = -cm_alpha / max(cl_alpha, 0.2)
        static_margin_norm = float(np.clip(sm / 0.30, 0.0, 1.0)) if sm > 0.0 else 0.0

        stall_alpha_deg = float(np.clip(22.0 - 2.5 * ar + cal.stall_alpha_offset_deg, 10.0, 24.0))
        polhamus_kv = float(cal.polhamus_kv) * max(0.0, 1.0 - ar_safe / 3.0)
        cl_max = float(np.clip(cl0_cal + cl_alpha * math.radians(stall_alpha_deg) * 0.85, 0.55, 1.45))
        cn_beta, cy_beta, cl_beta = estimate_lateral_derivatives_from_faces(
            faces=faces, cg_m=cg_m, ref_area_m2=s_ref, ref_span_m=b_ref, dihedral_deg=dihedral_deg
        )
        # Geometry-scaled dynamic damping derivatives (strip-theory) instead of fixed constants
        cg_x_val = float(cg_m[0])
        cg_z_val = float(cg_m[2])
        x_arm_sq = sum(p.area * ((float(p.collocation[0]) - cg_x_val) ** 2) for p in panels)
        z_arm_sq = sum(p.area * ((float(p.collocation[2]) - cg_z_val) ** 2) for p in panels)
        cm_q_strip = -2.0 * cl_alpha * (x_arm_sq / max(s_ref * c_ref * c_ref, 1.0e-7))
        cm_q_geom = float(np.clip(cm_q_strip * (abs(cal.cm_q_base) / 0.95) - 0.08, -1.5, -0.10))
        cl_p_strip = -2.0 * cl_alpha * (z_arm_sq / max(s_ref * b_ref * b_ref, 1.0e-7))
        cl_p_geom = float(np.clip(cl_p_strip * (abs(cal.cl_p_base) / 0.50) - 0.04, -0.80, -0.08))
        cn_r_geom = float(
            np.clip(
                -0.02 - 0.5 * abs(cn_beta) - 0.25 * (vert_wetted / s_ref) * (abs(cal.cn_r_base) / 0.22),
                -0.40,
                -0.02,
            )
        )

        return VLMPolar(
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
            cd0_ref_speed_mps=float(speed_mps),
            cd0_re_exp=float(cal.cd0_re_exp),
            x_ac_shift_c=float(cal.x_ac_shift_c),
            valid=True,
        )
