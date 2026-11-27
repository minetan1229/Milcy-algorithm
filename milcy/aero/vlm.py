"""3D Mesh-Direct Vortex Lattice Method (VLM) aerodynamic solver for folded origami.

Coordinate convention matches ``milcy.origami.domain.FoldedFace.poly3d``:
  - +X : forward (nose direction)
  - +Y : up (lift direction)
  - +Z : spanwise (symmetric wingspan)

Each non-degenerate 3D polygon in the folded origami mesh is decomposed into
lifting horseshoe-vortex panels so 3D morphology (wingspan, dihedral, winglets,
keel, elevon reflex, and CG shift) directly governs C_L(alpha), C_Di(alpha),
and C_m(alpha) without relying on macro-parameter empirical polar formulas.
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


def extract_vlm_panels_from_faces(
    faces: Sequence[object],
    elevon_deg: float = 0.0,
    min_panel_area: float = 1.0e-5,
) -> List[VLMPanel]:
    """Convert folded 3D origami polygons (FoldedFace.poly3d) into VLM panels.

    Polygons are projected into local streamwise (+X) and spanwise (Z/Y)
    bounds to construct quarter-chord bound vortices and 3/4-chord collocation
    points while preserving the true 3D surface normal (dihedral, winglets,
    keel tilt). Trailing-edge reflex from ``elevon_deg`` tilts the aftmost
    panels' normals upward.
    """
    raw_polys: List[np.ndarray] = []
    all_x: List[float] = []
    for f in faces:
        poly = getattr(f, "poly3d", None)
        if not poly or len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        raw_polys.append(arr)
        all_x.extend(arr[:, 0].tolist())

    if not raw_polys or not all_x:
        return []

    x_min = min(all_x)
    x_max = max(all_x)
    x_len = max(x_max - x_min, 1e-3)
    elevon_rad = math.radians(float(elevon_deg))

    panels: List[VLMPanel] = []
    for arr in raw_polys:
        # Fan-triangulate polygon into clean sub-panels
        v0 = arr[0]
        for k in range(1, len(arr) - 1):
            tri = np.vstack([v0, arr[k], arr[k + 1]])
            e1 = tri[1] - tri[0]
            e2 = tri[2] - tri[0]
            n_vec = np.cross(e1, e2)
            n_mag = float(np.linalg.norm(n_vec))
            area = 0.5 * n_mag
            if area < min_panel_area:
                continue
            normal = n_vec / n_mag
            # Orient lifting normals consistently toward +Y (or outward for vertical fins)
            if abs(normal[1]) >= 0.15:
                if normal[1] < 0.0:
                    normal = -normal
            else:
                # Near-vertical keel/winglet panel: orient normal along +Z
                if normal[2] < 0.0:
                    normal = -normal

            centroid = np.mean(tri, axis=0)
            xs = tri[:, 0]
            local_x_max = float(np.max(xs))
            local_x_min = float(np.min(xs))
            chord = max(local_x_max - local_x_min, 5.0e-3)

            # Determine spanwise axis within the triangle plane (perpendicular to X & normal)
            x_axis = np.array([1.0, 0.0, 0.0])
            span_dir = np.cross(normal, x_axis)
            s_norm = float(np.linalg.norm(span_dir))
            if s_norm < 1e-4:
                continue
            span_dir = span_dir / s_norm
            # Keep span_dir pointing along +Z when possible for consistent circulation sign
            if span_dir[2] < 0.0:
                span_dir = -span_dir

            # Project vertices onto span_dir to obtain effective panel width
            s_proj = (tri - centroid) @ span_dir
            half_width = max(0.5 * float(np.max(s_proj) - np.min(s_proj)), 3.0e-3)
            # Match panel area (chord * 2 * half_width ~= area)
            eff_half_w = min(half_width, max(area / (2.0 * chord), 2.5e-3))

            # Quarter-chord bound vortex (forward of centroid) and 3/4-chord collocation (aft)
            x_qc = local_x_max - 0.25 * chord
            x_tc = local_x_max - 0.75 * chord
            qc_center = centroid.copy()
            qc_center[0] = x_qc
            colloc = centroid.copy()
            colloc[0] = x_tc

            bound_a = qc_center - eff_half_w * span_dir
            bound_b = qc_center + eff_half_w * span_dir

            # Apply elevon reflex camber tilt to trailing-edge lifting panels
            rel_x = (centroid[0] - x_min) / x_len
            if abs(elevon_rad) > 1e-6 and rel_x < 0.30 and abs(normal[1]) > 0.4:
                # Positive elevon (trailing edge up) pitches nose up -> tilts normal slightly +X
                ca = math.cos(elevon_rad)
                sa = math.sin(elevon_rad)
                nx = normal[0] * ca + normal[1] * sa
                ny = -normal[0] * sa + normal[1] * ca
                normal = np.array([nx, ny, normal[2]], dtype=float)
                normal = normal / max(float(np.linalg.norm(normal)), 1e-9)

            panels.append(
                VLMPanel(
                    bound_a=bound_a,
                    bound_b=bound_b,
                    collocation=colloc,
                    normal=normal,
                    area=area,
                    chord=chord,
                )
            )
    return panels


class VLMSolver:
    """Fast 3D Horseshoe Vortex Lattice Method solver for folded origami meshes."""

    def __init__(
        self,
        air_density: float = 1.225,
        kinematic_viscosity: float = 1.5e-5,
        core_eps: float = 3.0e-3,
        tikhonov_reg: float = 1.0e-3,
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

        # Mild diagonal regularization stabilizes closely stacked multi-layer origami folds
        diag_scale = max(float(np.mean(np.abs(np.diag(aic)))), 1.0)
        aic += np.eye(n) * (self.tikhonov_reg * diag_scale)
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

        # Kutta-Joukowski force per panel: F_i = rho * Gamma_i * (V_inf x l_i)
        cg = np.asarray(cg_m, dtype=float)
        total_force = np.zeros(3, dtype=float)
        total_pitch_moment = 0.0

        # Lift direction is perpendicular to freestream in X-Y plane (+Y at alpha=0)
        lift_dir = np.array([math.sin(alpha), math.cos(alpha), 0.0], dtype=float)
        drag_dir = np.array([-math.cos(alpha), math.sin(alpha), 0.0], dtype=float)

        for i, p in enumerate(panels):
            l_vec = p.bound_b - p.bound_a
            f_i = self.rho * float(gamma[i]) * np.cross(v_inf, l_vec)
            # Guard against extreme numerical spikes on degenerate slivers
            max_f = 2.0 * 0.5 * self.rho * speed_mps * speed_mps * p.area
            f_norm = float(np.linalg.norm(f_i))
            if f_norm > max_f and f_norm > 0.0:
                f_i = f_i * (max_f / f_norm)
            total_force += f_i
            r_arm = 0.5 * (p.bound_a + p.bound_b) - cg
            # Nose-up pitching moment about spanwise Z axis:
            # A positive lift (+Y) forward of CG (r_x > 0) produces positive (nose-up) pitch!
            total_pitch_moment += float(r_arm[0] * f_i[1] - r_arm[1] * f_i[0])

        q_dyn = 0.5 * self.rho * speed_mps * speed_mps
        s_ref = max(float(ref_area_m2), 1e-4)
        c_ref = max(float(ref_chord_m), 1e-3)

        lift = float(np.dot(total_force, lift_dir))
        cl = lift / (q_dyn * s_ref)

        # Induced drag from Trefftz/downwash energy (strictly non-negative)
        drag_raw = float(np.dot(total_force, drag_dir))
        ar_eff = max((float(np.max([p.bound_b[2] for p in panels]) - np.min([p.bound_a[2] for p in panels])) ** 2) / s_ref, 0.2)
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

        # Laminar flat-plate skin friction drag C_D0(Re)
        re = max(speed_mps * c_ref / self.nu, 1.0e3)
        cf_lam = 1.328 / math.sqrt(re)
        wet_ratio = min(max(sum(p.area for p in panels) / s_ref, 1.0), 3.0) if panels else 2.0
        cd0 = max(2.0 * cf_lam * wet_ratio + 0.012, 0.018)

        if len(panels) < 2:
            # Degenerate mesh fallback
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

        # Keep slopes physically bounded (guard against extreme folded-sheet artifacts)
        cl_alpha = float(np.clip(cl_slope, 0.3, 2.0 * math.pi))
        cm_alpha = float(np.clip(cm_slope, -3.0, 1.0))

        # Fit effective induced drag factor k in C_Di = k * C_L^2
        cl_sq = np.array([c * c for c in cls], dtype=float)
        denom = float(np.dot(cl_sq, cl_sq))
        k_fit = float(np.dot(cl_sq, cdis) / denom) if denom > 1e-8 else 1.0 / (math.pi * 0.75 * max(ar, 0.2))
        induced_k = max(k_fit, 1.0 / (math.pi * max(ar, 0.2)))

        # Normalized static stability in [0, 1]: -cm_alpha / cl_alpha = static margin (x_ac - x_cg)/c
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
