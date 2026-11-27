"""3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver for folded origami.

Coordinate convention matches ``milcy.origami.domain.FoldedFace.poly3d``:
  - +X : forward (nose direction)
  - +Y : up (lift direction)
  - +Z : spanwise (symmetric wingspan)

To avoid unstructured-triangle trailing-vortex singularities and stacked
multi-layer paper duplication, ``extract_vlm_panels_from_faces`` samples the
3D folded origami mesh onto a structured spanwise-chordwise vortex lattice:
each spanwise strip carries chordwise horseshoe-vortex panels whose 3D height
and surface normal (dihedral, winglets, camber, sweep, and elevon reflex) are
sampled directly from the folded 3D faces, while trailing vortex filaments run
strictly along strip boundaries and never pierce downstream collocation points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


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
    static_margin_norm: float  # Normalized [0, 1] static pitch stability indicator
    dihedral_deg: float = 0.0
    elevon_deg: float = 0.0


def _biot_savart_segment(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    core_eps: float = 2.0e-3,
) -> np.ndarray:
    """Induced velocity per unit circulation from finite vortex segment a -> b at point p."""
    r1 = p - a
    r2 = p - b
    r0 = b - a
    cross = np.cross(r1, r2)
    cross_sq = float(np.dot(cross, cross)) + core_eps * core_eps * float(np.dot(r0, r0))
    n1 = math.sqrt(float(np.dot(r1, r1)) + core_eps * core_eps)
    n2 = math.sqrt(float(np.dot(r2, r2)) + core_eps * core_eps)
    dot_term = float(np.dot(r0, r1)) / n1 - float(np.dot(r0, r2)) / n2
    return (dot_term / (4.0 * math.pi * cross_sq)) * cross


def _biot_savart_semi_infinite(
    p: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    core_eps: float = 2.0e-3,
) -> np.ndarray:
    """Induced velocity per unit circulation from semi-infinite trailing vortex."""
    r = p - origin
    r_norm = math.sqrt(float(np.dot(r, r)) + core_eps * core_eps)
    cross = np.cross(direction, r)
    denom = r_norm * (r_norm - float(np.dot(direction, r))) + core_eps * core_eps
    return cross / (4.0 * math.pi * denom)


def _horseshoe_velocity(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    wake_dir: np.ndarray,
    core_eps: float = 2.0e-3,
) -> np.ndarray:
    """Induced velocity per unit Gamma from horseshoe vortex (wake -> a -> b -> wake)."""
    v_bound = _biot_savart_segment(p, a, b, core_eps=core_eps)
    v_trail_b = _biot_savart_semi_infinite(p, b, wake_dir, core_eps=core_eps)
    v_trail_a = -_biot_savart_semi_infinite(p, a, wake_dir, core_eps=core_eps)
    return v_bound + v_trail_b + v_trail_a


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


def extract_vlm_panels_from_faces(
    faces: Sequence[object],
    elevon_deg: float = 0.0,
    n_span: int = 8,
    n_chord: int = 4,
    min_panel_area: float = 1.0e-5,
) -> List[VLMPanel]:
    """Sample folded 3D origami faces onto a structured spanwise-chordwise VLM lattice.

    Each spanwise strip is projected onto the topmost lifting triangles of the
    folded origami mesh so 3D planform, sweep, dihedral, winglets, camber, and
    elevon reflex are captured directly without stacked-layer duplication or
    unstructured trailing-vortex collisions.
    """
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
            # Keep lifting surfaces (wings, dihedral, angled winglets); skip vertical keels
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

    elevon_rad = math.radians(float(elevon_deg))
    z_edges = np.linspace(z_min, z_max, n_span + 1)

    def sample_surface(px: float, pz: float) -> Optional[Tuple[float, np.ndarray]]:
        best_y: Optional[float] = None
        best_n: Optional[np.ndarray] = None
        for tri, normal in lifting_tris:
            bary = _point_in_tri_xz(px, pz, tri)
            if bary is not None:
                u, v, w = bary
                y_val = float(u * tri[0, 1] + v * tri[1, 1] + w * tri[2, 1])
                if best_y is None or y_val > best_y:
                    best_y = y_val
                    best_n = normal
        if best_y is None or best_n is None:
            return None
        return best_y, best_n

    panels: List[VLMPanel] = []
    probe_xs = np.linspace(x_min, x_max, 25)

    for j in range(n_span):
        za = float(z_edges[j])
        zb = float(z_edges[j + 1])
        zm = 0.5 * (za + zb)
        dz = zb - za

        # Find local leading edge (max X) and trailing edge (min X) along strip midpoint zm
        hit_xs = [float(x) for x in probe_xs if sample_surface(float(x), zm) is not None]
        if len(hit_xs) < 2:
            continue
        x_te = min(hit_xs)
        x_le = max(hit_xs)
        strip_chord = x_le - x_te
        if strip_chord < 8.0e-3:
            continue

        x_edges = np.linspace(x_le, x_te, n_chord + 1)  # Front (+X) to Back (-X)
        for ic in range(n_chord):
            xf = float(x_edges[ic])
            xb = float(x_edges[ic + 1])
            dc = xf - xb
            x_qc = xf - 0.25 * dc
            x_tc = xf - 0.75 * dc

            samp_c = sample_surface(x_tc, zm) or sample_surface(0.5 * (xf + xb), zm)
            if samp_c is None:
                continue
            yc, normal = samp_c
            normal = normal.copy()

            # Sample left/right quarter-chord heights for true 3D dihedral/winglet geometry
            samp_a = sample_surface(x_qc, za)
            samp_b = sample_surface(x_qc, zb)
            ya = samp_a[0] if samp_a is not None else yc
            yb = samp_b[0] if samp_b is not None else yc

            # Apply trailing-edge elevon reflex camber tilt on the aftmost chordwise panel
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
    """Fast 3D Horseshoe Vortex Lattice Method solver for folded origami meshes."""

    def __init__(
        self,
        air_density: float = 1.225,
        kinematic_viscosity: float = 1.5e-5,
        core_eps: float = 2.5e-3,
        tikhonov_reg: float = 1.0e-4,
    ) -> None:
        self.rho = float(air_density)
        self.nu = float(kinematic_viscosity)
        self.core_eps = float(core_eps)
        self.tikhonov_reg = float(tikhonov_reg)

    def _build_aic(self, panels: Sequence[VLMPanel]) -> np.ndarray:
        """Build Aerodynamic Influence Coefficient matrix A_ij = V_ind(j -> i) . n_i."""
        n = len(panels)
        aic = np.zeros((n, n), dtype=float)
        wake_dir = np.array([-1.0, 0.0, 0.0], dtype=float)  # Downstream is -X

        for i in range(n):
            pi = panels[i].collocation
            ni = panels[i].normal
            for j in range(n):
                pj = panels[j]
                v_ind = _horseshoe_velocity(pi, pj.bound_a, pj.bound_b, wake_dir, core_eps=self.core_eps)
                aic[i, j] = float(np.dot(v_ind, ni))

        diag_scale = max(float(np.mean(np.abs(np.diag(aic)))), 1.0)
        aic -= np.eye(n) * (self.tikhonov_reg * diag_scale)
        return aic

    def solve_alpha(
        self,
        panels: Sequence[VLMPanel],
        aic: np.ndarray,
        alpha_deg: float,
        speed_mps: float,
        cg_m: Tuple[float, float, float],
        ref_area_m2: float,
        ref_chord_m: float,
    ) -> Tuple[float, float, float]:
        """Solve panel circulations at a single angle of attack; return (CL, CDi, Cm)."""
        alpha = math.radians(float(alpha_deg))
        # Aircraft moves +X, so incoming freestream wind is (-V cos a, +V sin a, 0)
        v_inf = np.array([-speed_mps * math.cos(alpha), speed_mps * math.sin(alpha), 0.0], dtype=float)

        rhs = np.array([-float(np.dot(v_inf, p.normal)) for p in panels], dtype=float)
        try:
            gamma = np.linalg.solve(aic, rhs)
        except np.linalg.LinAlgError:
            gamma, *_ = np.linalg.lstsq(aic, rhs, rcond=None)

        cg = np.asarray(cg_m, dtype=float)
        total_force = np.zeros(3, dtype=float)
        total_pitch_moment = 0.0

        lift_dir = np.array([math.sin(alpha), math.cos(alpha), 0.0], dtype=float)
        drag_dir = np.array([-math.cos(alpha), math.sin(alpha), 0.0], dtype=float)

        for i, p in enumerate(panels):
            l_vec = p.bound_b - p.bound_a
            f_i = self.rho * float(gamma[i]) * np.cross(v_inf, l_vec)
            total_force += f_i
            r_arm = 0.5 * (p.bound_a + p.bound_b) - cg
            # Positive lift (+Y) forward of CG (r_x > 0) produces nose-up (+Z) pitching moment
            total_pitch_moment += float(r_arm[0] * f_i[1] - r_arm[1] * f_i[0])

        q_dyn = 0.5 * self.rho * speed_mps * speed_mps
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)

        lift = float(np.dot(total_force, lift_dir))
        cl = lift / (q_dyn * s_ref)

        drag_raw = float(np.dot(total_force, drag_dir))
        span_eff = max(float(np.max([p.bound_b[2] for p in panels]) - np.min([p.bound_a[2] for p in panels])), 1e-3)
        ar_eff = max((span_eff * span_eff) / s_ref, 0.2)
        cdi_floor = (cl * cl) / (math.pi * 0.85 * ar_eff)
        cdi = max(drag_raw / (q_dyn * s_ref), cdi_floor, 0.0)

        cm = total_pitch_moment / (q_dyn * s_ref * c_ref)
        return float(cl), float(cdi), float(cm)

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
    ) -> VLMPolar:
        """Compute a complete aerodynamic polar directly from folded 3D origami faces."""
        panels = extract_vlm_panels_from_faces(faces, elevon_deg=elevon_deg)
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)
        b_ref = max(float(ref_span_m), 1e-3)
        ar = (b_ref * b_ref) / s_ref

        re = max(speed_mps * c_ref / self.nu, 1.0e3)
        cf_lam = 1.328 / math.sqrt(re)
        wet_ratio = min(max(sum(p.area for p in panels) / s_ref, 1.0), 3.0) if panels else 2.0
        cd0 = max(2.0 * cf_lam * wet_ratio + 0.012, 0.018)

        if len(panels) < 2:
            cl_alpha = (2.0 * math.pi * ar) / (2.0 + math.sqrt(ar * ar + 4.0))
            return VLMPolar(
                cl0=0.0,
                cl_alpha=cl_alpha,
                cm0=0.0,
                cm_alpha=-0.10,
                cd0=cd0,
                induced_k=1.0 / (math.pi * 0.72 * max(ar, 0.2)),
                cl_max=0.90,
                stall_alpha_deg=16.0,
                panel_count=len(panels),
                ref_area_m2=s_ref,
                ref_chord_m=c_ref,
                ref_span_m=b_ref,
                static_margin_norm=0.5,
                dihedral_deg=dihedral_deg,
                elevon_deg=elevon_deg,
            )

        aic = self._build_aic(panels)
        alphas_deg = [-2.0, 2.0, 6.0, 10.0]
        cls: List[float] = []
        cdis: List[float] = []
        cms: List[float] = []
        for a in alphas_deg:
            cl, cdi, cm = self.solve_alpha(panels, aic, a, speed_mps, cg_m, s_ref, c_ref)
            cls.append(cl)
            cdis.append(cdi)
            cms.append(cm)

        alphas_rad = np.radians(alphas_deg)
        cl_slope, cl0 = np.polyfit(alphas_rad, cls, 1)
        cm_slope, cm0 = np.polyfit(alphas_rad, cms, 1)

        cl_alpha = float(np.clip(cl_slope, 0.3, 2.0 * math.pi))
        cm_alpha = float(np.clip(cm_slope, -3.0, 1.0))

        cl_sq = np.array([c * c for c in cls], dtype=float)
        denom = float(np.dot(cl_sq, cl_sq))
        k_fit = float(np.dot(cl_sq, cdis) / denom) if denom > 1e-8 else 1.0 / (math.pi * 0.75 * max(ar, 0.2))
        induced_k = max(k_fit, 1.0 / (math.pi * max(ar, 0.2)))

        sm = -cm_alpha / max(cl_alpha, 0.2)
        static_margin_norm = float(np.clip(0.5 + 1.5 * sm, 0.0, 1.0))

        stall_alpha_deg = float(np.clip(22.0 - 2.5 * ar, 12.0, 22.0))
        cl_max = float(np.clip(abs(cl0) + cl_alpha * math.radians(stall_alpha_deg) * 0.85, 0.65, 1.35))

        return VLMPolar(
            cl0=float(cl0),
            cl_alpha=cl_alpha,
            cm0=float(cm0),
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
        )
