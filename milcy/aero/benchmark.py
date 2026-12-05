"""Deterministic 6-DoF horizontal flight benchmark powered by 3D Mesh VLM (CPU/GPU batch).
Navigation Guide:
  - Entry point: DeterministicFlightBenchmark.evaluate_batch() / evaluate_candidate() / evaluate_high_fidelity()
  - Stage 2 flow: 3D folded faces -> VLMSolver polar (+ aeroelastic flex) -> LightweightFlight6DoF.simulate_batch()
    -> EvaluationMetric.deterministic_score (with perturbation worst-case blending)
  - Called by: milcy/search/engine.py, milcy/trim/nelder_mead.py, milcy/eval/robustness.py, milcy/cli.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

from milcy.aero.aero_model import evaluate_attached_aero_scalar
from milcy.aero.flight_6dof import FlightSummary, LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.interfaces import (
    SPEED_LOW_MPS,
    SPEED_MID_MPS,
    AircraftCandidate,
    BehaviorDescriptor,
    EvaluationMetric,
    FlightBenchmarkResult,
)
from milcy.origami.compiler import folded_nose_thickness_m, paper_thickness_m
from milcy.origami.layout import compute_origami_layout_params
from milcy.origami.genome import fold_genome
from milcy.aero.aeroelastic import (
    elastica_cantilever_tip,
    launch_keel_buckling_safety_factor,
    orthotropic_spanwise_modulus,
    torsional_divergence_speed_mps,
)


@dataclass(frozen=True)
class AeroelasticAssessment:
    """Complete quasi-static aeroelastic & structural safety assessment for a candidate."""

    tip_ratio: float
    dihedral_shift_deg: float
    stiffness_factor: float
    buckled: bool
    torsional_divergence_speed_mps: float
    keel_buckling_safety_factor: float
    torsional_divergence_margin: float = 0.0
    effective_sweep_deg: float = 0.0


def build_flexed_polar(
    polar: VLMPolar,
    tip_ratio: float,
    flex_dih_deg: float,
    *,
    cd0_override: Optional[float] = None,
    ref_speed_mps: Optional[float] = None,
) -> VLMPolar:
    """SSOT helper for constructing an aeroelastically flexed VLM polar (Stage 2, 2.5, and 4)."""
    cl_beta_flex = (
        max(-0.60, min(0.20, float(polar.cl_beta) - 0.8 * math.radians(flex_dih_deg)))
        if polar.cl_beta is not None
        else None
    )
    foreshorten_eff = max(0.55, 1.0 - 0.5 * (min(float(tip_ratio), 0.9) ** 2))
    base_cd0 = float(polar.cd0) if cd0_override is None else float(cd0_override)
    return replace(
        polar,
        dihedral_deg=polar.dihedral_deg + float(flex_dih_deg),
        cl_beta=cl_beta_flex,
        cd0=base_cd0 + 0.004 * min(float(tip_ratio), 0.5),
        induced_k=polar.induced_k / foreshorten_eff,
        ref_speed_mps=polar.ref_speed_mps if ref_speed_mps is None else float(ref_speed_mps),
    )


def _spanwise_layered_chord_profile(
    candidate: AircraftCandidate,
    semispan_m: float,
    fallback_chord_m: float,
    n_bins: int = 20,
) -> Tuple[List[float], float, float]:
    """Extract spanwise effective layered chord n_eff(s)*c(s), wing paper area [m^2], and LE ply count."""
    cached_fold = getattr(candidate, "_folded_cache", None)
    faces = cached_fold[1].faces if (isinstance(cached_fold, tuple) and len(cached_fold) == 2 and hasattr(cached_fold[1], "faces")) else None
    if not faces:
        return [max(fallback_chord_m, 1.0e-3)] * n_bins, 0.0, 1.0

    ds = max(semispan_m, 1.0e-3) / n_bins
    layered_c = [0.0] * n_bins
    x_min_bin = [1.0e9] * n_bins
    x_max_bin = [-1.0e9] * n_bins
    wing_area_total = 0.0
    for face in faces:
        verts = getattr(face, "poly3d", None)
        if not verts or len(verts) < 3:
            continue
        p0x, p0y, p0z = float(verts[0][0]), float(verts[0][1]), float(verts[0][2])
        for i in range(1, len(verts) - 1):
            p1x, p1y, p1z = float(verts[i][0]), float(verts[i][1]), float(verts[i][2])
            p2x, p2y, p2z = float(verts[i + 1][0]), float(verts[i + 1][1]), float(verts[i + 1][2])
            e1x, e1y, e1z = p1x - p0x, p1y - p0y, p1z - p0z
            e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
            crx = e1y * e2z - e1z * e2y
            cry = e1z * e2x - e1x * e2z
            crz = e1x * e2y - e1y * e2x
            area3d = 0.5 * math.sqrt(crx * crx + cry * cry + crz * crz)
            if area3d < 1.0e-9:
                continue
            nz_abs = abs(crz) / (2.0 * area3d)
            if nz_abs > 0.85:
                continue
            wing_area_total += area3d
            area_xz = 0.5 * abs(cry)
            az0, az1, az2 = abs(p0z), abs(p1z), abs(p2z)
            zlo_t, zhi_t = min(az0, az1, az2), max(az0, az1, az2)
            span_t = max(zhi_t - zlo_t, 1.0e-6)
            xlo_t, xhi_t = min(p0x, p1x, p2x), max(p0x, p1x, p2x)
            b0 = max(0, int(zlo_t / ds))
            b1 = min(n_bins - 1, int(zhi_t / ds))
            for k in range(b0, b1 + 1):
                z_lo, z_hi = k * ds, (k + 1) * ds
                overlap = max(0.0, min(zhi_t, z_hi) - max(zlo_t, z_lo))
                if overlap > 0.0:
                    layered_c[k] += 0.5 * (area_xz * (overlap / span_t)) / ds
                    if xlo_t < x_min_bin[k]:
                        x_min_bin[k] = xlo_t
                    if xhi_t > x_max_bin[k]:
                        x_max_bin[k] = xhi_t

    valid_vals = [v for v in layered_c if v > 1.0e-4]
    if not valid_vals:
        return [max(fallback_chord_m, 1.0e-3)] * n_bins, wing_area_total, 1.0
    floor_c = max(0.005, 0.25 * min(valid_vals))
    profile = [max(v, floor_c) for v in layered_c]
    # Estimate inboard leading-edge ply multiplier from root-half bins
    root_plies: List[float] = []
    for k in range(max(1, n_bins // 2)):
        c_env = x_max_bin[k] - x_min_bin[k]
        if c_env > 1.0e-3 and layered_c[k] > 0.0:
            root_plies.append(max(1.0, layered_c[k] / c_env))
    le_layers = (sum(root_plies) / len(root_plies)) if root_plies else 1.0
    return profile, wing_area_total, le_layers


def _compute_effective_sweep_deg(
    candidate: AircraftCandidate,
    semispan_m: float,
) -> float:
    """Estimate effective leading-edge sweep angle [deg] from the compiled 3D wing mesh."""
    cached_fold = getattr(candidate, "_folded_cache", None)
    faces = (
        cached_fold[1].faces
        if (isinstance(cached_fold, tuple) and len(cached_fold) == 2 and hasattr(cached_fold[1], "faces"))
        else None
    )
    if not faces:
        return 0.0

    b_half = max(float(semispan_m), 1.0e-3)
    z_root_lim = 0.25 * b_half
    z_tip_lim = 0.75 * b_half
    root_x_max = -1.0e9
    root_z_at_xmax = 0.0
    tip_x_max = -1.0e9
    tip_z_at_xmax = b_half
    has_root = False
    has_tip = False

    for face in faces:
        verts = getattr(face, "poly3d", None)
        if not verts or len(verts) < 3:
            continue
        p0x, p0y, p0z = float(verts[0][0]), float(verts[0][1]), float(verts[0][2])
        is_wing_face = False
        for i in range(1, len(verts) - 1):
            p1x, p1y, p1z = float(verts[i][0]), float(verts[i][1]), float(verts[i][2])
            p2x, p2y, p2z = float(verts[i + 1][0]), float(verts[i + 1][1]), float(verts[i + 1][2])
            e1x, e1y, e1z = p1x - p0x, p1y - p0y, p1z - p0z
            e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
            crx = e1y * e2z - e1z * e2y
            cry = e1z * e2x - e1x * e2z
            crz = e1x * e2y - e1y * e2x
            area3d = 0.5 * math.sqrt(crx * crx + cry * cry + crz * crz)
            if area3d >= 1.0e-9 and (abs(crz) / (2.0 * area3d)) <= 0.85:
                is_wing_face = True
                break
        if not is_wing_face:
            continue
        for v in verts:
            vx = float(v[0])
            az = abs(float(v[2]))
            if az <= z_root_lim and vx > root_x_max:
                root_x_max = vx
                root_z_at_xmax = az
                has_root = True
            if az >= z_tip_lim and vx > tip_x_max:
                tip_x_max = vx
                tip_z_at_xmax = az
                has_tip = True

    if not (has_root and has_tip):
        return 0.0
    dz = max(tip_z_at_xmax - root_z_at_xmax, 0.25 * b_half)
    dx_le = root_x_max - tip_x_max
    sweep_deg = math.degrees(math.atan2(dx_le, dz))
    if not math.isfinite(sweep_deg):
        return 0.0
    return float(max(-30.0, min(70.0, sweep_deg)))


def _rejected_metric(speed_mps: float, status: str = "rejected") -> EvaluationMetric:
    return EvaluationMetric(
        speed_mps=speed_mps,
        flight_time_s=0.0,
        max_ld_ratio=0.0,
        steady_glide_fraction=0.0,
        stability=0.0,
        distance_m=0.0,
        max_altitude_m=0.0,
        landed=False,
        crashed=True,
        diverged=False,
        status=status,
        bounce_count=0,
        max_abs_roll_deg=0.0,
        ground_skim_fraction=0.0,
    )


def _solve_nonlinear_trim_alpha_rad(polar: VLMPolar) -> Optional[float]:
    """Solve exact attached nonlinear pitching-moment equilibrium Cm(alpha) = 0 [rad].

    Accounts for Polhamus leading-edge vortex pitch coupling via ``evaluate_attached_aero_scalar``.
    Returns ``None`` when the polar is statically neutral/unstable (cm_alpha >= -1e-4).
    """
    cm_alpha = float(polar.cm_alpha)
    if (not math.isfinite(cm_alpha)) or cm_alpha >= -1.0e-4:
        return None
    cl_alpha = float(polar.cl_alpha)
    cl0 = float(polar.cl0)
    cm0 = float(polar.cm0)
    cd0 = float(polar.cd0)
    induced_k = float(polar.induced_k)
    polhamus_kv = float(polar.polhamus_kv)
    polhamus_cm_coeff = float(polar.polhamus_cm_coeff)
    cl_max = float(polar.cl_max)
    x_ac_rel = cm_alpha / max(cl_alpha, 0.2)

    alpha_lin = -cm0 / cm_alpha
    if abs(polhamus_kv) <= 1.0e-12:
        return float(alpha_lin) if math.isfinite(alpha_lin) else None

    def _cm(alpha_rad: float) -> float:
        _, _, _, cm_att = evaluate_attached_aero_scalar(
            alpha=alpha_rad,
            cl_lin=cl0 + cl_alpha * alpha_rad,
            cm_lin=cm0 + cm_alpha * alpha_rad,
            cd0=cd0,
            induced_k=induced_k,
            polhamus_kv=polhamus_kv,
            x_ac_rel=x_ac_rel,
            polhamus_cm_coeff=polhamus_cm_coeff,
            cl_max=cl_max,
        )
        return float(cm_att)

    lo_dom = -math.radians(30.0)
    hi_dom = math.radians(45.0)
    n_grid = 30
    step = (hi_dom - lo_dom) / n_grid
    best_bracket: Optional[Tuple[float, float, float, float]] = None
    best_dist = float("inf")
    prev_a = lo_dom
    prev_f = _cm(prev_a)
    if math.isfinite(prev_f) and abs(prev_f) <= 1.0e-12:
        return prev_a
    for idx in range(1, n_grid + 1):
        cur_a = lo_dom + idx * step
        cur_f = _cm(cur_a)
        if not (math.isfinite(prev_f) and math.isfinite(cur_f)):
            prev_a, prev_f = cur_a, cur_f
            continue
        if abs(cur_f) <= 1.0e-12:
            return cur_a
        if (prev_f > 0.0 and cur_f < 0.0) or (prev_f < 0.0 and cur_f > 0.0):
            mid_a = 0.5 * (prev_a + cur_a)
            dist = abs(mid_a - alpha_lin) if math.isfinite(alpha_lin) else abs(mid_a)
            if dist < best_dist:
                best_dist = dist
                best_bracket = (prev_a, cur_a, prev_f, cur_f)
        prev_a, prev_f = cur_a, cur_f

    if best_bracket is None:
        return float(alpha_lin) if math.isfinite(alpha_lin) else None

    a_lo, a_hi, f_lo, _ = best_bracket
    for _ in range(52):
        a_mid = 0.5 * (a_lo + a_hi)
        f_mid = _cm(a_mid)
        if not math.isfinite(f_mid):
            break
        if abs(f_mid) <= 1.0e-12 or (a_hi - a_lo) <= 1.0e-12:
            return float(a_mid)
        if (f_lo > 0.0 and f_mid > 0.0) or (f_lo < 0.0 and f_mid < 0.0):
            a_lo, f_lo = a_mid, f_mid
        else:
            a_hi = a_mid
    return float(0.5 * (a_lo + a_hi))


def stall_and_zoom_factor(
    polar: VLMPolar,
    low_max_alt_m: float,
    mid_max_alt_m: float,
    launch_alt_m: float = 1.5,
) -> float:
    """Penalize pitch-up zoom-climb stall on level throws and narrow trim-to-stall margins."""
    # Level-throw zoom-climb penalty (climbing >0.35m at 6 m/s or >0.55m at 10 m/s induces phugoid stall)
    zoom_low = max(0.0, float(low_max_alt_m) - (launch_alt_m + 0.35))
    zoom_mid = max(0.0, float(mid_max_alt_m) - (launch_alt_m + 0.55))
    zoom_f = math.exp(-1.1 * zoom_low) * math.exp(-0.85 * zoom_mid)
    # Trim angle of attack & stall margin check (exact nonlinear Polhamus Cm(alpha) = 0 equilibrium)
    alpha_trim_rad = _solve_nonlinear_trim_alpha_rad(polar)
    if alpha_trim_rad is not None and math.isfinite(alpha_trim_rad):
        alpha_trim_deg = math.degrees(alpha_trim_rad)
        excess_trim = max(0.0, alpha_trim_deg - 8.5)
        stall_margin = float(polar.stall_alpha_deg) - alpha_trim_deg
        margin_deficit = max(0.0, 8.0 - stall_margin)
        trim_f = math.exp(-0.18 * excess_trim) * math.exp(-0.22 * margin_deficit)
    else:
        # Neutral or statically unstable pitch slope has no valid positive trim equilibrium
        trim_f = 0.05
    return float(max(0.05, min(1.0, zoom_f * trim_f)))


def static_pitch_stability_factor(
    cm_alpha: float,
    cl_alpha: Optional[float] = None,
    cn_beta: Optional[float] = None,
    cl_beta: Optional[float] = None,
) -> float:
    """Continuous pitch & lateral static-stability gate penalizing unstable designs.

    When cl_alpha is supplied, gates on normalized static margin SM = -cm_alpha / max(cl_alpha, 0.3)
    requiring SM >= 0.05 for full credit; otherwise falls back to cm_alpha <= -0.04.
    Statically unstable designs (cm_alpha >= 0.0) decay steeply toward 0.02.
    """
    cma = float(cm_alpha)
    if not math.isfinite(cma):
        return 0.02
    if cma >= 0.0:
        if cl_alpha is None:
            pitch_f = max(0.05, 0.45 * math.exp(-8.0 * cma))
        else:
            pitch_f = max(0.02, 0.15 * math.exp(-15.0 * cma))
    elif cl_alpha is not None and math.isfinite(float(cl_alpha)):
        sm = -cma / max(float(cl_alpha), 0.3)
        if sm >= 0.05:
            pitch_f = 1.0
        else:
            frac = max(0.0, sm / 0.05)
            pitch_f = 0.20 + 0.80 * frac
    else:
        if cma <= -0.02:
            pitch_f = 1.0
        else:
            frac = (-cma) / 0.02
            pitch_f = 0.20 + 0.80 * frac

    lat_f = 1.0
    if cn_beta is not None and math.isfinite(float(cn_beta)):
        cnb = float(cn_beta)
        if cnb > 0.0:
            lat_f *= max(0.55, math.exp(-6.0 * cnb))
    if cl_beta is not None and math.isfinite(float(cl_beta)):
        clb = float(cl_beta)
        if clb > 0.005:
            lat_f *= max(0.55, math.exp(-6.0 * (clb - 0.005)))
    return float(pitch_f * lat_f)


def _summary_to_metric(speed_mps: float, res: FlightSummary, launch_altitude_m: float = 1.5) -> EvaluationMetric:
    return EvaluationMetric(
        speed_mps=speed_mps,
        flight_time_s=res.flight_time_s,
        max_ld_ratio=res.max_ld_ratio,
        steady_glide_fraction=res.steady_glide_fraction,
        stability=res.stability,
        distance_m=res.distance_m,
        max_altitude_m=res.max_altitude_m,
        landed=res.landed,
        crashed=res.crashed,
        diverged=res.diverged,
        status=res.status,
        bounce_count=0,
        max_abs_roll_deg=res.max_abs_roll_deg,
        ground_skim_fraction=res.ground_skim_fraction,
        launch_altitude_m=launch_altitude_m,
        landing_vy_mps=res.landing_vy_mps,
    )


class DeterministicFlightBenchmark:
    """Zero-wind, fixed-launch horizontal benchmark using 3D Mesh VLM + Batch 6DoF (CPU/GPU)."""

    LOW_SPEED_MPS = SPEED_LOW_MPS
    MID_SPEED_MPS = SPEED_MID_MPS
    LAUNCH_ALTITUDE_M = 1.5
    LAUNCH_PITCH_DEG = 0.0

    def __init__(
        self,
        duration_s: float = 6.0,
        dt: float = 0.002,
        device: str = "auto",
        vlm_solver: Optional[VLMSolver] = None,
        flight_sim: Optional[LightweightFlight6DoF] = None,
        perturbation_weight: float = 0.25,
    ) -> None:
        self.duration_s = float(duration_s)
        self.dt = float(dt)
        self.device = device
        self.perturbation_weight = max(0.0, min(1.0, float(perturbation_weight)))
        self.vlm = vlm_solver or VLMSolver(device=device)
        self.sim = flight_sim or LightweightFlight6DoF(device=device)

    def build_polar(
        self,
        candidate: AircraftCandidate,
        speed_mps: float = 8.0,
        n_span: int = 10,
        n_chord: int = 5,
    ) -> VLMPolar:
        """Compute (or reuse cached) VLMPolar directly from candidate's folded 3D origami faces."""
        geom = candidate.geometry
        if geom is None:
            raise ValueError("Candidate has no compiled AirframeGeometry")

        spd = float(speed_mps)
        ref_area = float(geom.planform_area_m2 or geom.wing_area_m2)
        ref_chord = float(geom.chord_m)
        ref_span = float(geom.wingspan_m)
        cg_ok = len(geom.cg_m) == 3 and all(math.isfinite(float(v)) for v in geom.cg_m)
        if not (
            math.isfinite(spd)
            and spd > 0.0
            and math.isfinite(ref_area)
            and ref_area > 0.0
            and math.isfinite(ref_chord)
            and ref_chord > 0.0
            and math.isfinite(ref_span)
            and ref_span > 0.0
            and cg_ok
        ):
            return self.vlm._invalid_polar(
                ref_area_m2=ref_area,
                ref_chord_m=ref_chord,
                ref_span_m=ref_span,
            )

        layout = compute_origami_layout_params(candidate.config)
        geom_key = (
            layout,
            float(getattr(candidate.config, "paper_gsm", 100.0)),
            float(getattr(candidate.config.nose, "nose_ballast_g", 0.0)),
            float(getattr(candidate.config, "grain_angle_deg", 0.0)),
            bool(getattr(candidate.config.keel, "has_lock_fold", True)),
        )
        layer_count = int(getattr(geom, "keel_layers", 4) or 4)
        nose_thick_m = folded_nose_thickness_m(
            paper_gsm=float(candidate.config.paper_gsm),
            fold_count=int(layout.fold_count),
        )
        base_cache_key = (
            geom_key,
            int(n_span),
            int(n_chord),
            self.vlm.calibration,
            float(self.vlm.rho),
            float(self.vlm.nu),
            float(self.vlm.core_eps),
            float(self.vlm.tikhonov_reg),
            tuple(float(v) for v in geom.cg_m),
            float(geom.planform_area_m2 or geom.wing_area_m2),
            float(geom.chord_m),
            float(geom.wingspan_m),
            layer_count,
            float(nose_thick_m),
        )
        cached_map = getattr(candidate, "_vlm_polar_cache", None)
        if isinstance(cached_map, dict) and base_cache_key in cached_map:
            base_polar, wet_ratio, cn_r_phys = cached_map[base_cache_key]
            if base_polar.valid and self.vlm.polar_is_finite(base_polar):
                if abs(float(base_polar.ref_speed_mps) - spd) <= 1.0e-12:
                    return base_polar
                return self.vlm.rescale_polar_for_speed(
                    base_polar,
                    speed_mps=spd,
                    wet_ratio=wet_ratio,
                    layer_count=layer_count,
                    nose_thickness_m=nose_thick_m,
                    cn_r_phys=cn_r_phys,
                )

        cached_fold = getattr(candidate, "_folded_cache", None)
        if (
            isinstance(cached_fold, tuple)
            and len(cached_fold) == 2
            and (cached_fold[0] == candidate.config or cached_fold[0] == geom_key)
        ):
            folded = cached_fold[1]
        else:
            if candidate.raw_genome is None:
                raise ValueError("Candidate has no compiled raw_genome")
            folded = fold_genome(candidate.raw_genome, paper_gsm=float(candidate.config.paper_gsm))
            setattr(candidate, "_folded_cache", (geom_key, folded))

        polar = self.vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=speed_mps,
            elevon_deg=0.0,
            dihedral_deg=float(layout.dihedral),
            n_span=n_span,
            n_chord=n_chord,
            layer_count=layer_count,
            nose_thickness_m=nose_thick_m,
        )
        inv_pair = getattr(self.vlm, "_last_speed_invariants", None)
        if (
            polar.valid
            and self.vlm.polar_is_finite(polar)
            and isinstance(inv_pair, tuple)
            and len(inv_pair) == 2
        ):
            wet_r, cn_r_p = float(inv_pair[0]), float(inv_pair[1])
            if math.isfinite(wet_r) and math.isfinite(cn_r_p):
                if not isinstance(cached_map, dict):
                    cached_map = {}
                elif len(cached_map) >= 4:
                    cached_map.pop(next(iter(cached_map)))
                cached_map[base_cache_key] = (polar, wet_r, cn_r_p)
                setattr(candidate, "_vlm_polar_cache", cached_map)
        return polar

    @staticmethod
    def compute_aeroelastic_assessment(
        candidate: AircraftCandidate,
        polar: VLMPolar,
        speed_mps: float = 10.0,
    ) -> AeroelasticAssessment:
        """Compute spatially varying EI(s) elastica deflection, buckling state, V_div, and keel buckling SF."""
        geom = candidate.geometry
        if geom is None:
            return AeroelasticAssessment(
                tip_ratio=1.0,
                dihedral_shift_deg=30.0,
                stiffness_factor=0.0,
                buckled=True,
                torsional_divergence_speed_mps=0.0,
                keel_buckling_safety_factor=0.0,
            )
        semispan = max(0.5 * float(geom.wingspan_m), 1.0e-3)
        s_ref = max(float(geom.planform_area_m2 or geom.wing_area_m2), 1.0e-4)
        c_mean = max(s_ref / max(float(geom.wingspan_m), 1.0e-3), 1.0e-2)
        paper_gsm = float(getattr(candidate.config, "paper_gsm", 100.0))
        t_m = paper_thickness_m(paper_gsm)
        grain_deg = float(getattr(candidate.config, "grain_angle_deg", 0.0))
        e_span = orthotropic_spanwise_modulus(e_md_pa=4.5e9, anisotropy_ratio=1.8, grain_angle_deg=grain_deg)
        e_long = orthotropic_spanwise_modulus(e_md_pa=4.5e9, anisotropy_ratio=1.8, grain_angle_deg=grain_deg - 90.0)
        nu = 0.25
        plate_d = e_span * (t_m ** 3) / (12.0 * (1.0 - nu * nu))

        # Spatially varying EI(s) = n_eff(s) * plate_d * c(s) directly from real 3D mesh layers
        # (no full-span winglet +35% inflation and no full-span nose fold_count multiplication).
        layered_c_prof, wing_area_m2, le_layers = _spanwise_layered_chord_profile(
            candidate, semispan_m=semispan, fallback_chord_m=c_mean, n_bins=20
        )
        ei_profile = [max(lc * plate_d, 1.0e-15) for lc in layered_c_prof]
        ei_mean = sum(ei_profile) / len(ei_profile)

        # Uncapped physical aerodynamic bending load with wing-mass inertia relief:
        #   L_bend = 0.5 * q_lift * (1 - f_wing_mass)
        cl_load = max(0.20, min(0.85, abs(polar.cl0 + polar.cl_alpha * math.radians(4.0))))
        q_lift = 0.5 * 1.225 * (speed_mps ** 2) * s_ref * cl_load
        if wing_area_m2 > 0.0 and geom.mass_kg > 1.0e-6:
            f_wing_mass = min(0.65, max(0.0, (wing_area_m2 * paper_gsm * 1.0e-3) / float(geom.mass_kg)))
        else:
            f_wing_mass = 0.55
        half_lift_n = 0.5 * q_lift * (1.0 - f_wing_mass)
        w_npm = 0.45 * (half_lift_n / semispan)

        z_tip, y_tip, theta_tip = elastica_cantilever_tip(
            semispan, w_npm, ei_mean, n_steps=40, follower_load=True, ei_profile_nm2=ei_profile
        )
        finite_tip = (
            math.isfinite(semispan)
            and math.isfinite(float(z_tip))
            and math.isfinite(float(y_tip))
            and math.isfinite(float(theta_tip))
        )
        raw_tip_ratio = max(0.0, float(y_tip) / semispan) if finite_tip else 1.0
        buckled = (
            (not finite_tip)
            or (not math.isfinite(raw_tip_ratio))
            or (float(z_tip) <= 0.0)
            or (abs(float(theta_tip)) > math.radians(45.0))
            or (raw_tip_ratio > 0.45)
        )
        tip_ratio = 1.0 if (not finite_tip or float(z_tip) <= 0.0 or abs(float(theta_tip)) > 0.5 * math.pi) else min(1.0, raw_tip_ratio)
        dihedral_shift_deg = 30.0 if (not finite_tip or float(z_tip) <= 0.0) else min(
            30.0, math.degrees(math.atan2(y_tip, max(z_tip, 1.0e-6))) * 0.5
        )
        stiffness_factor = math.exp(-2.5 * max(0.0, tip_ratio - 0.25))

        eff_sweep_deg = _compute_effective_sweep_deg(candidate, semispan_m=semispan)
        v_div_mps, _ = torsional_divergence_speed_mps(
            semispan_m=semispan,
            mean_chord_m=c_mean,
            thickness_m=t_m,
            cl_alpha_per_rad=max(float(polar.cl_alpha), 1.0),
            leading_edge_layers=le_layers,
            sweep_deg=eff_sweep_deg,
        )
        v_div_val = float(v_div_mps)
        v_div_margin = (
            v_div_val / max(float(speed_mps), 1.0e-6)
            if math.isfinite(v_div_val)
            else 0.0
        )
        if (not math.isfinite(v_div_val)) or v_div_margin < 1.0:
            buckled = True
            stiffness_factor = 0.0
        elif v_div_margin < 1.25:
            div_ratio = max(0.0, min(1.0, (v_div_margin - 1.0) / 0.25))
            stiffness_factor *= 0.75 + 0.25 * div_ratio

        local_keel_layers = int(
            candidate.metadata.get("grip_cg_layers", 0)
            or getattr(geom, "keel_layers", 2)
            or 2
        )
        keel_sf, _, _ = launch_keel_buckling_safety_factor(
            mass_kg=float(geom.mass_kg),
            keel_height_m=float(getattr(geom, "keel_height_m", 0.015) or 0.015),
            thickness_m=t_m,
            keel_layers=max(1, local_keel_layers),
            launch_speed_mps=float(speed_mps),
            e_longitudinal_pa=e_long,
        )
        keel_sf_val = float(keel_sf)
        if (not math.isfinite(keel_sf_val)) or keel_sf_val < 0.35:
            buckled = True
            stiffness_factor = 0.0
        elif keel_sf_val < 1.0:
            keel_ratio = max(0.0, min(1.0, (keel_sf_val - 0.35) / 0.65))
            stiffness_factor *= 0.5 + 0.5 * keel_ratio
        return AeroelasticAssessment(
            tip_ratio=float(tip_ratio),
            dihedral_shift_deg=float(dihedral_shift_deg),
            stiffness_factor=float(stiffness_factor),
            buckled=bool(buckled),
            torsional_divergence_speed_mps=v_div_val,
            keel_buckling_safety_factor=keel_sf_val,
            torsional_divergence_margin=float(v_div_margin),
            effective_sweep_deg=float(eff_sweep_deg),
        )

    @staticmethod
    def compute_aeroelastic_flex(
        candidate: AircraftCandidate,
        polar: VLMPolar,
        speed_mps: float = 10.0,
    ) -> Tuple[float, float, float]:
        """Compute wingtip deflection ratio, effective dihedral shift [deg], and stiffness penalty."""
        assess = DeterministicFlightBenchmark.compute_aeroelastic_assessment(
            candidate, polar, speed_mps=speed_mps
        )
        return assess.tip_ratio, assess.dihedral_shift_deg, assess.stiffness_factor

    def evaluate_batch(self, candidates: Sequence[AircraftCandidate]) -> List[FlightBenchmarkResult]:
        """Evaluate multiple candidates simultaneously in one vectorized/GPU 6-DoF batch."""
        results: List[Optional[FlightBenchmarkResult]] = [None] * len(candidates)
        use_pert = self.perturbation_weight > 0.0
        stride = 5 if use_pert else 2
        batch_indices: List[int] = []
        batch_flex: List[AeroelasticAssessment] = []
        batch_base_polars: List[Tuple[VLMPolar, float, float]] = []
        batch_polars: List[VLMPolar] = []
        batch_masses: List[float] = []
        batch_inertias: List[Optional[Tuple[float, float, float]]] = []
        batch_inertia_products: List[Optional[Tuple[float, float, float]]] = []
        batch_speeds: List[float] = []
        batch_pitches: List[float] = []
        batch_rolls: List[float] = []

        for idx, cand in enumerate(candidates):
            geom = cand.geometry
            if geom is None or not cand.metadata.get("tier0_valid", False):
                res_fail = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason="Tier 0 invalid or missing geometry",
                )
                cand.benchmark = res_fail
                results[idx] = res_fail
                continue
            polar = self.build_polar(cand, speed_mps=8.0)
            if not polar.valid:
                res_fail = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="degenerate_mesh"),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="degenerate_mesh"),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason="Degenerate mesh with insufficient lifting VLM panels",
                )
                cand.benchmark = res_fail
                results[idx] = res_fail
                continue
            assess = self.compute_aeroelastic_assessment(
                cand, polar, speed_mps=self.MID_SPEED_MPS
            )
            if assess.buckled:
                rej_reason = (
                    "Aeroelastic torsional divergence"
                    if (
                        assess.torsional_divergence_margin < 1.0
                        and assess.tip_ratio <= 0.45
                        and assess.keel_buckling_safety_factor >= 0.35
                    )
                    else "Aeroelastic wing buckling/collapse"
                )
                res_fail = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="aeroelastic_buckling"),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="aeroelastic_buckling"),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason=rej_reason,
                )
                cand.benchmark = res_fail
                results[idx] = res_fail
                continue
            tip_ratio, flex_dih_deg = assess.tip_ratio, assess.dihedral_shift_deg
            # Exact O(1) speed-specific viscous Re & cn_r rescaling (SSOT parity with Stage 2.5 evaluate_high_fidelity)
            polar_low = self.build_polar(cand, speed_mps=self.LOW_SPEED_MPS)
            polar_mid = self.build_polar(cand, speed_mps=self.MID_SPEED_MPS)
            cd0_low_re = float(polar_low.cd0)
            cd0_mid_re = float(polar_mid.cd0)
            polar_mid_flex = build_flexed_polar(
                polar_mid,
                tip_ratio,
                flex_dih_deg,
            )
            batch_indices.append(idx)
            batch_flex.append(assess)
            batch_base_polars.append((polar, cd0_low_re, cd0_mid_re))
            # Nominal low-speed & mid-speed (with aeroelastic wing flex) flights
            batch_polars.extend([polar_low, polar_mid_flex])
            batch_masses.extend([geom.mass_kg, geom.mass_kg])
            batch_inertias.extend([geom.inertia_kg_m2, geom.inertia_kg_m2])
            batch_inertia_products.extend([geom.inertia_products_kg_m2, geom.inertia_products_kg_m2])
            batch_speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS])
            batch_pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG])
            batch_rolls.extend([0.0, 0.0])

            if use_pert:
                # Direction 2: Physics-model & fold-error perturbation ensemble (worst-case gate)
                cl_a_pert = polar_low.cl_alpha * 0.90
                cm_a_pert = polar_low.cm_alpha + 0.025
                sm_pert = -cm_a_pert / max(cl_a_pert, 0.2)
                sm_norm_pert = float(min(1.0, max(0.0, sm_pert / 0.30))) if sm_pert > 0.0 else 0.0
                polar_drag_stall = replace(
                    polar_low,
                    cd0=polar_low.cd0 * 1.20,
                    cl_alpha=cl_a_pert,
                    stall_alpha_deg=max(8.0, polar_low.stall_alpha_deg - 2.5),
                    cm0=polar_low.cm0 - 0.015,
                    cm_alpha=cm_a_pert,
                    static_margin_norm=sm_norm_pert,
                )
                # Symmetric +/- roll/yaw trim jitter prevents asymmetric-elevon reward hacking
                polar_trim_pos = replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 + 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 - 0.0015,
                )
                polar_trim_neg = replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 - 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 + 0.0015,
                )
                batch_polars.extend([polar_drag_stall, polar_trim_pos, polar_trim_neg])
                batch_masses.extend([geom.mass_kg, geom.mass_kg, geom.mass_kg])
                batch_inertias.extend([geom.inertia_kg_m2, geom.inertia_kg_m2, geom.inertia_kg_m2])
                batch_inertia_products.extend([geom.inertia_products_kg_m2, geom.inertia_products_kg_m2, geom.inertia_products_kg_m2])
                batch_speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS, self.MID_SPEED_MPS])
                batch_pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG + 2.0, self.LAUNCH_PITCH_DEG + 2.0])
                batch_rolls.extend([0.0, 4.0, -4.0])

        if batch_polars:
            summaries = self.sim.simulate_batch(
                polars=batch_polars,
                masses_kg=batch_masses,
                launch_speeds_mps=batch_speeds,
                launch_pitches_deg=batch_pitches,
                launch_rolls_deg=batch_rolls,
                launch_altitudes_m=[self.LAUNCH_ALTITUDE_M] * len(batch_polars),
                duration_s=self.duration_s,
                dt=self.dt,
                inertias_kg_m2=batch_inertias,
                inertia_products_kg_m2=batch_inertia_products,
            )
            for k, idx in enumerate(batch_indices):
                cand = candidates[idx]
                geom = cand.geometry
                assert geom is not None
                base = stride * k
                polar, cd0_low_val, cd0_mid_val = batch_base_polars[k]
                low_m = _summary_to_metric(self.LOW_SPEED_MPS, summaries[base])
                mid_m = _summary_to_metric(self.MID_SPEED_MPS, summaries[base + 1])

                if low_m.diverged or mid_m.diverged:
                    res = FlightBenchmarkResult(
                        low_speed=low_m,
                        mid_speed=mid_m,
                        composite_score=0.0,
                        valid=False,
                        rejection_reason="Flight diverged",
                    )
                    cand.benchmark = res
                else:
                    nominal_score = 0.5 * (low_m.deterministic_score + mid_m.deterministic_score)
                    stab_factor = static_pitch_stability_factor(polar.cm_alpha, cl_alpha=polar.cl_alpha, cn_beta=polar.cn_beta, cl_beta=polar.cl_beta) * stall_and_zoom_factor(polar, low_m.max_altitude_m, mid_m.max_altitude_m, self.LAUNCH_ALTITUDE_M)
                    if use_pert:
                        pert_a = _summary_to_metric(self.LOW_SPEED_MPS, summaries[base + 2])
                        pert_b_pos = _summary_to_metric(self.MID_SPEED_MPS, summaries[base + 3])
                        pert_b_neg = _summary_to_metric(self.MID_SPEED_MPS, summaries[base + 4])
                        worst_pert = min(
                            pert_a.deterministic_score,
                            pert_b_pos.deterministic_score,
                            pert_b_neg.deterministic_score,
                        )
                        w = self.perturbation_weight
                        composite = ((1.0 - w) * nominal_score + w * worst_pert) * batch_flex[k].stiffness_factor * stab_factor
                    else:
                        worst_pert = nominal_score
                        composite = nominal_score * batch_flex[k].stiffness_factor * stab_factor
                    area = max(geom.planform_area_m2 or geom.wing_area_m2, 1e-4)
                    cand.descriptor = BehaviorDescriptor(
                        wing_loading_kg_m2=geom.mass_kg / area,
                        static_stability=polar.static_margin_norm,
                        aspect_ratio=geom.planform_aspect_ratio or geom.aspect_ratio,
                    )
                    cand.metadata["vlm_polar"] = {
                        "cl0": polar.cl0,
                        "cl_alpha": polar.cl_alpha,
                        "cm0": polar.cm0,
                        "cm_alpha": polar.cm_alpha,
                        "cd0_low": float(cd0_low_val),
                        "cd0_mid": float(cd0_mid_val),
                        "cd0": polar.cd0,
                        "induced_k": polar.induced_k,
                        "cl_roll0": polar.cl_roll0,
                        "cn_yaw0": polar.cn_yaw0,
                        "cn_beta": polar.cn_beta,
                        "cy_beta": polar.cy_beta,
                        "cl_beta": polar.cl_beta,
                        "panel_count": polar.panel_count,
                        "nominal_score": float(nominal_score),
                        "perturbation_worst_score": float(worst_pert),
                        "aeroelastic_tip_ratio": float(batch_flex[k].tip_ratio),
                        "aeroelastic_dihedral_deg": float(batch_flex[k].dihedral_shift_deg),
                        "stiffness_factor": float(batch_flex[k].stiffness_factor),
                        "aeroelastic_buckled": bool(batch_flex[k].buckled),
                        "torsional_divergence_speed_mps": float(batch_flex[k].torsional_divergence_speed_mps),
                        "torsional_divergence_margin": float(batch_flex[k].torsional_divergence_margin),
                        "effective_sweep_deg": float(batch_flex[k].effective_sweep_deg),
                        "keel_buckling_safety_factor": float(batch_flex[k].keel_buckling_safety_factor),
                        "static_stability_factor": float(stab_factor),
                        "static_margin_norm": float(polar.static_margin_norm),
                    }
                    res = FlightBenchmarkResult(
                        low_speed=low_m,
                        mid_speed=mid_m,
                        composite_score=float(composite),
                        valid=True,
                    )
                    cand.benchmark = res
                results[idx] = res

        return [r for r in results if r is not None]

    def evaluate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
        """Evaluate a single candidate (runs low & mid speeds together in one 2-element batch)."""
        return self.evaluate_batch([candidate])[0]

    def evaluate_candidate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
        return self.evaluate(candidate)

    def evaluate_high_fidelity(
        self,
        candidate: AircraftCandidate,
        n_span: int = 12,
        n_chord: int = 6,
    ) -> FlightBenchmarkResult:
        """Stage 2.5 high-fidelity re-evaluation with finer VLM lattice & speed-specific Re polars."""
        geom = candidate.geometry
        if geom is None or not candidate.metadata.get("tier0_valid", False):
            res_fail = FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS),
                composite_score=0.0,
                valid=False,
                rejection_reason="Tier 0 invalid or missing geometry",
            )
            candidate.benchmark = res_fail
            if isinstance(candidate.metadata.get("vlm_polar"), dict):
                candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            return res_fail
        polar_low = self.build_polar(candidate, speed_mps=self.LOW_SPEED_MPS, n_span=n_span, n_chord=n_chord)
        polar_mid = self.build_polar(candidate, speed_mps=self.MID_SPEED_MPS, n_span=n_span, n_chord=n_chord)
        if not polar_low.valid or not polar_mid.valid:
            res_degen = FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="degenerate_mesh"),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="degenerate_mesh"),
                composite_score=0.0,
                valid=False,
                rejection_reason="Degenerate mesh under high-fidelity VLM lattice",
            )
            candidate.benchmark = res_degen
            if isinstance(candidate.metadata.get("vlm_polar"), dict):
                candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            return res_degen
        assess = self.compute_aeroelastic_assessment(
            candidate, polar_mid, speed_mps=self.MID_SPEED_MPS
        )
        if assess.buckled:
            rej_reason_hf = (
                "Aeroelastic torsional divergence"
                if (
                    assess.torsional_divergence_margin < 1.0
                    and assess.tip_ratio <= 0.45
                    and assess.keel_buckling_safety_factor >= 0.35
                )
                else "Aeroelastic wing buckling/collapse"
            )
            res_buckled = FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="aeroelastic_buckling"),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="aeroelastic_buckling"),
                composite_score=0.0,
                valid=False,
                rejection_reason=rej_reason_hf,
            )
            candidate.benchmark = res_buckled
            if isinstance(candidate.metadata.get("vlm_polar"), dict):
                candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            return res_buckled
        tip_ratio, flex_dih_deg, stiff_factor = (
            assess.tip_ratio,
            assess.dihedral_shift_deg,
            assess.stiffness_factor,
        )
        polar_mid_flex = build_flexed_polar(polar_mid, tip_ratio, flex_dih_deg)
        polars = [polar_low, polar_mid_flex]
        speeds = [self.LOW_SPEED_MPS, self.MID_SPEED_MPS]
        pitches = [self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG]
        rolls = [0.0, 0.0]
        use_pert = self.perturbation_weight > 0.0
        if use_pert:
            cl_a_pert = polar_low.cl_alpha * 0.90
            cm_a_pert = polar_low.cm_alpha + 0.025
            sm_pert = -cm_a_pert / max(cl_a_pert, 0.2)
            sm_norm_pert = float(min(1.0, max(0.0, sm_pert / 0.30))) if sm_pert > 0.0 else 0.0
            polars.extend([
                replace(
                    polar_low,
                    cd0=polar_low.cd0 * 1.20,
                    cl_alpha=cl_a_pert,
                    stall_alpha_deg=max(8.0, polar_low.stall_alpha_deg - 2.5),
                    cm0=polar_low.cm0 - 0.015,
                    cm_alpha=cm_a_pert,
                    static_margin_norm=sm_norm_pert,
                ),
                replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 + 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 - 0.0015,
                ),
                replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 - 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 + 0.0015,
                ),
            ])
            speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS, self.MID_SPEED_MPS])
            pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG + 2.0, self.LAUNCH_PITCH_DEG + 2.0])
            rolls.extend([0.0, 4.0, -4.0])

        summaries = self.sim.simulate_batch(
            polars=polars,
            masses_kg=[geom.mass_kg] * len(polars),
            launch_speeds_mps=speeds,
            launch_pitches_deg=pitches,
            launch_rolls_deg=rolls,
            launch_altitudes_m=[self.LAUNCH_ALTITUDE_M] * len(polars),
            duration_s=self.duration_s,
            dt=self.dt,
            inertias_kg_m2=[geom.inertia_kg_m2] * len(polars),
            inertia_products_kg_m2=[geom.inertia_products_kg_m2] * len(polars),
        )
        low_m = _summary_to_metric(self.LOW_SPEED_MPS, summaries[0])
        mid_m = _summary_to_metric(self.MID_SPEED_MPS, summaries[1])
        if low_m.diverged or mid_m.diverged:
            res_div = FlightBenchmarkResult(
                low_speed=low_m,
                mid_speed=mid_m,
                composite_score=0.0,
                valid=False,
                rejection_reason="High-fidelity flight diverged",
            )
            candidate.benchmark = res_div
            if isinstance(candidate.metadata.get("vlm_polar"), dict):
                candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            return res_div
        nominal_score = 0.5 * (low_m.deterministic_score + mid_m.deterministic_score)
        stab_factor = static_pitch_stability_factor(0.5 * (polar_low.cm_alpha + polar_mid.cm_alpha), cl_alpha=0.5 * (polar_low.cl_alpha + polar_mid.cl_alpha), cn_beta=polar_mid.cn_beta, cl_beta=polar_mid.cl_beta) * stall_and_zoom_factor(polar_mid, low_m.max_altitude_m, mid_m.max_altitude_m, self.LAUNCH_ALTITUDE_M)
        if use_pert:
            pert_a = _summary_to_metric(self.LOW_SPEED_MPS, summaries[2])
            pert_b_pos = _summary_to_metric(self.MID_SPEED_MPS, summaries[3])
            pert_b_neg = _summary_to_metric(self.MID_SPEED_MPS, summaries[4])
            worst_pert = min(
                pert_a.deterministic_score,
                pert_b_pos.deterministic_score,
                pert_b_neg.deterministic_score,
            )
            w = self.perturbation_weight
            composite = ((1.0 - w) * nominal_score + w * worst_pert) * stiff_factor * stab_factor
        else:
            worst_pert = nominal_score
            composite = nominal_score * stiff_factor * stab_factor

        res = FlightBenchmarkResult(
            low_speed=low_m,
            mid_speed=mid_m,
            composite_score=float(composite),
            valid=True,
        )
        area_hf = max(geom.planform_area_m2 or geom.wing_area_m2, 1e-4)
        candidate.descriptor = BehaviorDescriptor(
            wing_loading_kg_m2=geom.mass_kg / area_hf,
            static_stability=0.5 * (polar_low.static_margin_norm + polar_mid.static_margin_norm),
            aspect_ratio=geom.planform_aspect_ratio or geom.aspect_ratio,
        )
        candidate.benchmark = res
        candidate.metadata["vlm_polar"] = {
            "cl0": polar_mid.cl0,
            "cl_alpha": polar_mid.cl_alpha,
            "cm0": polar_mid.cm0,
            "cm_alpha": polar_mid.cm_alpha,
            "cd0_low": polar_low.cd0,
            "cd0_mid": polar_mid.cd0,
            "cd0": polar_mid.cd0,
            "induced_k": polar_mid.induced_k,
            "cl_roll0": polar_mid.cl_roll0,
            "cn_yaw0": polar_mid.cn_yaw0,
            "cn_beta": polar_mid.cn_beta,
            "cy_beta": polar_mid.cy_beta,
            "cl_beta": polar_mid.cl_beta,
            "panel_count": polar_mid.panel_count,
            "nominal_score": float(nominal_score),
            "perturbation_worst_score": float(worst_pert),
            "aeroelastic_tip_ratio": float(tip_ratio),
            "aeroelastic_dihedral_deg": float(flex_dih_deg),
            "stiffness_factor": float(stiff_factor),
            "aeroelastic_buckled": bool(assess.buckled),
            "torsional_divergence_speed_mps": float(assess.torsional_divergence_speed_mps),
            "torsional_divergence_margin": float(assess.torsional_divergence_margin),
            "effective_sweep_deg": float(assess.effective_sweep_deg),
            "keel_buckling_safety_factor": float(assess.keel_buckling_safety_factor),
            "static_stability_factor": float(stab_factor),
            "static_margin_norm": float(0.5 * (polar_low.static_margin_norm + polar_mid.static_margin_norm)),
            "high_fidelity_lattice": f"{n_span}x{n_chord}",
        }
        return res
