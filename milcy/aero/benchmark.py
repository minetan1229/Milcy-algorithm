"""Deterministic 6-DoF horizontal flight benchmark powered by 3D Mesh VLM (CPU/GPU batch).
Navigation Guide:
  - Entry point: DeterministicFlightBenchmark.evaluate_batch() / evaluate_candidate() / evaluate_high_fidelity()
  - Stage 2 flow: 3D folded faces -> VLMSolver polar (+ aeroelastic flex) -> LightweightFlight6DoF.simulate_batch()
    -> EvaluationMetric.deterministic_score (with perturbation worst-case blending)
  - Called by: milcy/search/engine.py, milcy/trim/nelder_mead.py, milcy/eval/robustness.py, milcy/cli.py
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional, Sequence, Tuple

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
from milcy.aero.aeroelastic import elastica_cantilever_tip, orthotropic_spanwise_modulus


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


def _sanitize_dihedral_deg(raw_dihedral: object) -> Tuple[float, bool]:
    """Validate finiteness and clamp dihedral angle to physical [-5.0, 15.0] deg."""
    if raw_dihedral is None or isinstance(raw_dihedral, bool):
        return 0.0, False
    try:
        val = float(raw_dihedral)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0, False
    if not math.isfinite(val):
        return 0.0, False
    return max(-5.0, min(15.0, val)), True


def apply_aeroelastic_flex_to_polar(
    polar: VLMPolar,
    tip_ratio: float,
    flex_dih_deg: float,
    ref_speed_mps: Optional[float] = None,
) -> VLMPolar:
    """Apply aeroelastic wing flex (dihedral, cl_beta, flex drag, foreshortened induced_k) consistently."""
    cl_beta_flex = (
        max(-0.60, min(0.20, float(polar.cl_beta) - 0.8 * math.radians(flex_dih_deg)))
        if polar.cl_beta is not None
        else None
    )
    foreshorten_eff = max(0.55, 1.0 - 0.5 * (min(tip_ratio, 0.9) ** 2))
    flex_cd0_add = 0.004 * min(tip_ratio, 0.5)
    return replace(
        polar,
        dihedral_deg=polar.dihedral_deg + flex_dih_deg,
        cl_beta=cl_beta_flex,
        cd0=polar.cd0 + flex_cd0_add,
        cd0_form_ref=(polar.cd0_form_ref + flex_cd0_add) if polar.cd0_form_ref is not None else None,
        induced_k=polar.induced_k / foreshorten_eff,
        ref_speed_mps=float(ref_speed_mps) if ref_speed_mps is not None else polar.ref_speed_mps,
    )


def stall_and_zoom_factor(
    polar: VLMPolar,
    low_max_alt_m: float,
    mid_max_alt_m: float,
    launch_alt_m: float = 1.5,
) -> float:
    """Penalize pitch-up zoom-climb stall on level throws and narrow trim-to-stall margins."""
    if not (
        math.isfinite(float(low_max_alt_m))
        and math.isfinite(float(mid_max_alt_m))
        and math.isfinite(float(launch_alt_m))
        and math.isfinite(float(polar.cm0))
        and math.isfinite(float(polar.cm_alpha))
        and math.isfinite(float(polar.stall_alpha_deg))
    ):
        return 0.05
    # Level-throw zoom-climb penalty (climbing >0.35m at 6 m/s or >0.55m at 10 m/s induces phugoid stall)
    zoom_low = max(0.0, float(low_max_alt_m) - (launch_alt_m + 0.35))
    zoom_mid = max(0.0, float(mid_max_alt_m) - (launch_alt_m + 0.55))
    zoom_f = math.exp(-1.1 * zoom_low) * math.exp(-0.85 * zoom_mid)
    # Trim angle of attack & stall margin check
    if polar.cm_alpha < -1.0e-4:
        alpha_trim_deg = math.degrees(-polar.cm0 / polar.cm_alpha)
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
    )


def _is_symmetric_for_mirror(
    polar: VLMPolar,
    inertia_products: Optional[Tuple[float, float, float]],
) -> bool:
    """Return True when aircraft is strictly laterally symmetric so +/- mirror roll pert is redundant."""
    if abs(float(polar.cl_roll0)) > 1.0e-12 or abs(float(polar.cn_yaw0)) > 1.0e-12:
        return False
    if inertia_products is not None:
        if abs(float(inertia_products[1])) > 1.0e-15 or abs(float(inertia_products[2])) > 1.0e-15:
            return False
    return True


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


        geom_key = (
            compute_origami_layout_params(candidate.config),
            float(getattr(candidate.config, "paper_gsm", 100.0)),
            float(getattr(candidate.config.nose, "nose_ballast_g", 0.0)),
            float(getattr(candidate.config, "grain_angle_deg", 0.0)),
        )
        cache_key = (
            geom_key,
            float(speed_mps),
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
            int(getattr(geom, "keel_layers", 4) or 4),
        )
        cached = getattr(candidate, "_vlm_polar_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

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

        dih_deg, dih_ok = _sanitize_dihedral_deg(getattr(candidate.config.wing, "dihedral_deg", 0.0))
        if not dih_ok:
            return VLMPolar(
                cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0,
                cd0=0.4, induced_k=1.0, cl_max=0.0, stall_alpha_deg=10.0,
                panel_count=0,
                ref_area_m2=float(geom.planform_area_m2 or geom.wing_area_m2),
                ref_chord_m=float(geom.chord_m),
                ref_span_m=float(geom.wingspan_m),
                static_margin_norm=0.0, dihedral_deg=0.0,
                elevon_deg=0.0, ref_speed_mps=float(speed_mps), valid=False,
            )
        polar = self.vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=speed_mps,
            elevon_deg=0.0,
            dihedral_deg=dih_deg,
            n_span=n_span,
            n_chord=n_chord,
            layer_count=int(getattr(geom, "keel_layers", 4) or 4),
            nose_thickness_m=folded_nose_thickness_m(
                paper_gsm=float(candidate.config.paper_gsm),
                fold_count=int(getattr(candidate.config.nose, "fold_count", 4)),
            ),
        )
        setattr(candidate, "_vlm_polar_cache", (cache_key, polar))
        return polar

    def build_polars_multi_speed(
        self,
        candidate: AircraftCandidate,
        speeds: Tuple[float, ...] = (LOW_SPEED_MPS, MID_SPEED_MPS),
        n_span: int = 10,
        n_chord: int = 5,
    ) -> List[VLMPolar]:
        """Build speed-specific VLM polars in one batched LU solve (SSOT across evaluate/evaluate_batch/high-fidelity)."""
        geom = candidate.geometry
        if geom is None:
            raise ValueError("Candidate has no compiled AirframeGeometry")

        geom_key = (
            compute_origami_layout_params(candidate.config),
            float(getattr(candidate.config, "paper_gsm", 80.0)),
            float(getattr(candidate.config.nose, "nose_ballast_g", 0.0)),
            float(getattr(candidate.config, "grain_angle_deg", 0.0)),
            float(getattr(candidate.config.wing, "elevon_left_deg", 0.0)),
            float(getattr(candidate.config.wing, "elevon_right_deg", 0.0)),
        )
        speeds_key = tuple(float(s) for s in speeds)
        cache_key = (
            geom_key,
            speeds_key,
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
            int(getattr(geom, "keel_layers", 4) or 4),
        )
        cached = getattr(candidate, "_vlm_polar_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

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

        dih_deg, dih_ok = _sanitize_dihedral_deg(getattr(candidate.config.wing, "dihedral_deg", 0.0))
        if not dih_ok:
            return [
                VLMPolar(
                    cl0=0.0, cl_alpha=0.0, cm0=0.0, cm_alpha=0.0,
                    cd0=0.4, induced_k=1.0, cl_max=0.0, stall_alpha_deg=10.0,
                    panel_count=0,
                    ref_area_m2=float(geom.planform_area_m2 or geom.wing_area_m2),
                    ref_chord_m=float(geom.chord_m),
                    ref_span_m=float(geom.wingspan_m),
                    static_margin_norm=0.0, dihedral_deg=0.0,
                    elevon_deg=0.0, ref_speed_mps=float(spd), valid=False,
                )
                for spd in speeds_key
            ]
        raw_fc = getattr(candidate.config.nose, "fold_count", 4)
        safe_fc = max(3, min(5, int(raw_fc))) if (not isinstance(raw_fc, bool) and isinstance(raw_fc, (int, float)) and math.isfinite(float(raw_fc))) else 4
        polars = self.vlm.evaluate_mesh_multi_speed(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speeds=speeds_key,
            elevon_deg=0.0,
            dihedral_deg=dih_deg,
            n_span=n_span,
            n_chord=n_chord,
            layer_count=int(getattr(geom, "keel_layers", 4) or 4),
            nose_thickness_m=folded_nose_thickness_m(
                paper_gsm=float(candidate.config.paper_gsm),
                fold_count=safe_fc,
            ),
        )
        setattr(candidate, "_vlm_polar_cache", (cache_key, polars))
        return polars

    @staticmethod
    def compute_aeroelastic_flex(
        candidate: AircraftCandidate,
        polar: VLMPolar,
        speed_mps: float = 10.0,
    ) -> Tuple[float, float, float]:
        """Compute wingtip deflection ratio, effective dihedral shift [deg], and stiffness penalty.

        Uses orthotropic paper bending modulus + inextensible elastica cantilever model.
        """
        geom = candidate.geometry
        if geom is None:
            return 0.0, 0.0, 1.0
        semispan = max(0.5 * float(geom.wingspan_m), 1.0e-3)
        s_ref = max(float(geom.planform_area_m2 or geom.wing_area_m2), 1.0e-4)
        c_mean = max(s_ref / max(float(geom.wingspan_m), 1.0e-3), 1.0e-2)
        raw_gsm = getattr(candidate.config, "paper_gsm", 80.0)
        raw_grain = getattr(candidate.config, "grain_angle_deg", 0.0)
        raw_fc = getattr(getattr(candidate.config, "nose", None), "fold_count", 4)
        if (
            raw_gsm is None
            or isinstance(raw_gsm, bool)
            or raw_grain is None
            or isinstance(raw_grain, bool)
            or raw_fc is None
            or isinstance(raw_fc, bool)
            or isinstance(speed_mps, bool)
        ):
            return 1.0, 30.0, 0.0
        try:
            gsm_val = float(raw_gsm)
            grain_deg = float(raw_grain)
            fc_f = float(raw_fc)
            spd_val = float(speed_mps)
        except (TypeError, ValueError):
            return 1.0, 30.0, 0.0
        if (
            not (math.isfinite(gsm_val) and math.isfinite(grain_deg) and math.isfinite(fc_f) and math.isfinite(spd_val))
            or gsm_val <= 0.0
            or spd_val < 0.0
        ):
            return 1.0, 30.0, 0.0

        t_m = paper_thickness_m(gsm_val)
        e_span = orthotropic_spanwise_modulus(e_md_pa=4.5e9, anisotropy_ratio=1.8, grain_angle_deg=grain_deg)
        if not math.isfinite(e_span) or e_span <= 0.0:
            return 1.0, 30.0, 0.0

        # Bounded two-section beam equivalent stiffness (inboard multi-ply nose pocket + single-ply outboard wing)
        layout = compute_origami_layout_params(candidate.config)
        has_winglet = bool(layout.has_winglet and layout.winglet_v_top >= layout.elevon_v + 0.06)
        fold_count = max(3, min(5, int(round(fc_f))))
        raw_nose_len = getattr(getattr(candidate.config, "nose", None), "nose_length_ratio", 0.28)
        nose_len = max(0.15, min(0.55, float(raw_nose_len) if (raw_nose_len is not None and math.isfinite(float(raw_nose_len))) else 0.28))
        eta_le = min(0.22, 0.06 + 0.03 * (fold_count - 3) + 0.20 * nose_len)
        r_ply = float(fold_count - 1)  # Unbonded stacked plies scale linearly (2x..4x)
        one_minus_eta_c = (1.0 - eta_le) ** 3
        k_le = 1.0 / (one_minus_eta_c + (1.0 - one_minus_eta_c) / r_ply)
        # Modest bounded winglet flange stiffening scaled by spanwise flange height & sin^2(theta)
        wl_frac = max(0.0, min(0.25, float(layout.winglet_v_top - layout.elevon_v))) if has_winglet else 0.0
        winglet_stiff = (
            1.0 + 0.40 * wl_frac * (math.sin(math.radians(abs(float(layout.winglet_angle)))) ** 2)
            if has_winglet
            else 1.0
        )
        k_struct = max(1.0, min(1.85, k_le * winglet_stiff))
        ei_nm2 = k_struct * e_span * (c_mean * (t_m ** 3) / 12.0)
        # Realistic launch-transient aerodynamic load (capped at 3.5g); elliptic/triangular
        # spanwise lift distribution produces ~0.45x the tip deflection of a uniform load.
        cl_load = max(0.20, min(0.85, abs(polar.cl0 + polar.cl_alpha * math.radians(4.0))))
        q_lift = 0.5 * 1.225 * (spd_val ** 2) * s_ref * cl_load
        half_lift_n = 0.5 * min(q_lift, max(3.5 * float(geom.mass_kg) * 9.80665, 1.0e-3))
        w_npm = 0.45 * (half_lift_n / semispan)
        z_tip, y_tip, theta_tip = elastica_cantilever_tip(semispan, w_npm, ei_nm2, n_steps=40, follower_load=True)
        buckled = (
            (not math.isfinite(float(z_tip)))
            or (not math.isfinite(float(y_tip)))
            or (not math.isfinite(float(theta_tip)))
            or (float(z_tip) <= 0.0)
            or (abs(float(theta_tip)) > 0.5 * math.pi)
        )
        tip_ratio = 1.0 if buckled else max(0.0, float(y_tip) / semispan)
        dihedral_shift_deg = 30.0 if buckled else min(30.0, math.degrees(math.atan2(y_tip, max(z_tip, 1.0e-6))) * 0.5)
        # Hard-reject buckled wings (stiffness_factor=0.0); smooth penalty beyond 25% semispan deflection
        stiffness_factor = 0.0 if buckled else math.exp(-2.5 * max(0.0, tip_ratio - 0.25))
        return float(tip_ratio), float(dihedral_shift_deg), float(stiffness_factor)

    def evaluate_batch(self, candidates: Sequence[AircraftCandidate]) -> List[FlightBenchmarkResult]:
        """Evaluate multiple candidates simultaneously in one vectorized/GPU 6-DoF batch."""
        results: List[Optional[FlightBenchmarkResult]] = [None] * len(candidates)
        use_pert = self.perturbation_weight > 0.0
        batch_indices: List[int] = []
        batch_offsets: List[int] = []
        batch_mirrors: List[bool] = []
        batch_flex: List[Tuple[float, float, float]] = []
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
            polar_low, polar_mid = self.build_polars_multi_speed(
                cand, speeds=(self.LOW_SPEED_MPS, self.MID_SPEED_MPS)
            )
            if not polar_low.valid or not polar_mid.valid:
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
            tip_ratio, flex_dih_deg, stiff_factor = self.compute_aeroelastic_flex(
                cand, polar_mid, speed_mps=self.MID_SPEED_MPS
            )
            if stiff_factor <= 0.0:
                res_buckle = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="buckled"),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="buckled"),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason="Aeroelastic wing buckling or invalid stiffness parameters",
                )
                cand.benchmark = res_buckle
                results[idx] = res_buckle
                continue
            polar_mid_flex = apply_aeroelastic_flex_to_polar(
                polar_mid, tip_ratio, flex_dih_deg, ref_speed_mps=self.MID_SPEED_MPS
            )
            batch_indices.append(idx)
            batch_offsets.append(len(batch_polars))
            batch_flex.append((tip_ratio, flex_dih_deg, stiff_factor))
            batch_base_polars.append((polar_mid, polar_low.cd0, polar_mid.cd0))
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
                    cd0_friction_ref=(polar_low.cd0_friction_ref * 1.20) if polar_low.cd0_friction_ref is not None else None,
                    cd0_form_ref=(polar_low.cd0_form_ref * 1.20) if polar_low.cd0_form_ref is not None else None,
                    cl_alpha=cl_a_pert,
                    stall_alpha_deg=max(8.0, polar_low.stall_alpha_deg - 2.5),
                    cm0=polar_low.cm0 + max(-0.012, min(-0.002, float(polar_low.cm_alpha) * math.radians(1.5))),
                    cm_alpha=cm_a_pert,
                    static_margin_norm=sm_norm_pert,
                )
                # Symmetric +/- roll/yaw trim jitter prevents asymmetric-elevon reward hacking
                polar_trim_pos = replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cd0_friction_ref=(polar_mid_flex.cd0_friction_ref * 1.15) if polar_mid_flex.cd0_friction_ref is not None else None,
                    cd0_form_ref=(polar_mid_flex.cd0_form_ref * 1.15) if polar_mid_flex.cd0_form_ref is not None else None,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 + 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 + 0.0015,
                )
                is_sym = _is_symmetric_for_mirror(polar_mid_flex, geom.inertia_products_kg_m2)
                batch_mirrors.append(is_sym)
                if is_sym:
                    batch_polars.extend([polar_drag_stall, polar_trim_pos])
                    batch_masses.extend([geom.mass_kg, geom.mass_kg])
                    batch_inertias.extend([geom.inertia_kg_m2, geom.inertia_kg_m2])
                    batch_inertia_products.extend([geom.inertia_products_kg_m2, geom.inertia_products_kg_m2])
                    batch_speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS])
                    batch_pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG + 2.0])
                    batch_rolls.extend([0.0, 4.0])
                else:
                    polar_trim_neg = replace(
                        polar_mid_flex,
                        cd0=polar_mid_flex.cd0 * 1.15,
                        cd0_friction_ref=(polar_mid_flex.cd0_friction_ref * 1.15) if polar_mid_flex.cd0_friction_ref is not None else None,
                        cd0_form_ref=(polar_mid_flex.cd0_form_ref * 1.15) if polar_mid_flex.cd0_form_ref is not None else None,
                        cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                        cm0=polar_mid_flex.cm0 + 0.015,
                        cl_roll0=polar_mid_flex.cl_roll0 - 0.0035,
                        cn_yaw0=polar_mid_flex.cn_yaw0 - 0.0015,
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
                base = batch_offsets[k]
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
                        pert_b_neg = pert_b_pos if batch_mirrors[k] else _summary_to_metric(self.MID_SPEED_MPS, summaries[base + 4])
                        worst_pert = min(
                            pert_a.deterministic_score,
                            pert_b_pos.deterministic_score,
                            pert_b_neg.deterministic_score,
                        )
                        w = self.perturbation_weight
                        pert_gate = 0.15 if worst_pert <= 0.0 else 1.0
                        composite = ((1.0 - w) * nominal_score + w * worst_pert) * batch_flex[k][2] * stab_factor * pert_gate
                    else:
                        worst_pert = nominal_score
                        composite = nominal_score * batch_flex[k][2] * stab_factor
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
                        "aeroelastic_tip_ratio": float(batch_flex[k][0]),
                        "aeroelastic_dihedral_deg": float(batch_flex[k][1]),
                        "stiffness_factor": float(batch_flex[k][2]),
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
        geom_key = (
            compute_origami_layout_params(candidate.config),
            float(getattr(candidate.config, "paper_gsm", 100.0)),
            float(getattr(candidate.config.nose, "nose_ballast_g", 0.0)),
            float(getattr(candidate.config, "grain_angle_deg", 0.0)),
        )
        cached_fold = getattr(candidate, "_folded_cache", None)
        if isinstance(cached_fold, tuple) and len(cached_fold) == 2 and (cached_fold[0] == candidate.config or cached_fold[0] == geom_key):
            folded = cached_fold[1]
        else:
            if candidate.raw_genome is None:
                raise ValueError("Candidate has no compiled raw_genome")
            folded = fold_genome(candidate.raw_genome, paper_gsm=float(candidate.config.paper_gsm))
            setattr(candidate, "_folded_cache", (geom_key, folded))
        dih_deg_hf, dih_ok_hf = _sanitize_dihedral_deg(getattr(candidate.config.wing, "dihedral_deg", 0.0))
        if not dih_ok_hf:
            res_dih = FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="invalid_dihedral"),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="invalid_dihedral"),
                composite_score=0.0,
                valid=False,
                rejection_reason="Non-finite dihedral_deg",
            )
            candidate.benchmark = res_dih
            return res_dih
        polar_low, polar_mid, polar_8 = self.vlm.evaluate_mesh_multi_speed(
            faces=folded.faces, cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m, ref_span_m=geom.wingspan_m,
            speeds=(self.LOW_SPEED_MPS, self.MID_SPEED_MPS, 8.0),
            elevon_deg=0.0, dihedral_deg=dih_deg_hf,
            n_span=n_span, n_chord=n_chord,
            layer_count=int(getattr(geom, "keel_layers", 4) or 4),
            nose_thickness_m=folded_nose_thickness_m(
                paper_gsm=float(candidate.config.paper_gsm),
                fold_count=int(getattr(candidate.config.nose, "fold_count", 4)),
            ),
        )
        cache_key_8 = (
            geom_key,
            8.0,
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
            int(getattr(geom, "keel_layers", 4) or 4),
        )
        setattr(candidate, "_vlm_polar_cache", (cache_key_8, polar_8))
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
        tip_ratio, flex_dih_deg, stiff_factor = self.compute_aeroelastic_flex(
            candidate, polar_mid, speed_mps=self.MID_SPEED_MPS
        )
        if stiff_factor <= 0.0:
            res_buckle = FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="buckled"),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="buckled"),
                composite_score=0.0,
                valid=False,
                rejection_reason="Aeroelastic wing buckling or invalid stiffness parameters",
            )
            candidate.benchmark = res_buckle
            if isinstance(candidate.metadata.get("vlm_polar"), dict):
                candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            return res_buckle
        polar_mid_flex = apply_aeroelastic_flex_to_polar(polar_mid, tip_ratio, flex_dih_deg)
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
                    cd0_friction_ref=(polar_low.cd0_friction_ref * 1.20) if polar_low.cd0_friction_ref is not None else None,
                    cd0_form_ref=(polar_low.cd0_form_ref * 1.20) if polar_low.cd0_form_ref is not None else None,
                    cl_alpha=cl_a_pert,
                    stall_alpha_deg=max(8.0, polar_low.stall_alpha_deg - 2.5),
                    cm0=polar_low.cm0 + max(-0.012, min(-0.002, float(polar_low.cm_alpha) * math.radians(1.5))),
                    cm_alpha=cm_a_pert,
                    static_margin_norm=sm_norm_pert,
                ),
                replace(
                    polar_mid_flex,
                    cd0=polar_mid_flex.cd0 * 1.15,
                    cd0_friction_ref=(polar_mid_flex.cd0_friction_ref * 1.15) if polar_mid_flex.cd0_friction_ref is not None else None,
                    cd0_form_ref=(polar_mid_flex.cd0_form_ref * 1.15) if polar_mid_flex.cd0_form_ref is not None else None,
                    cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                    cm0=polar_mid_flex.cm0 + 0.015,
                    cl_roll0=polar_mid_flex.cl_roll0 + 0.0035,
                    cn_yaw0=polar_mid_flex.cn_yaw0 + 0.0015,
                ),
            ])
            speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS])
            pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG + 2.0])
            rolls.extend([0.0, 4.0])
            is_sym_hf = _is_symmetric_for_mirror(polar_mid_flex, geom.inertia_products_kg_m2)
            if not is_sym_hf:
                polars.append(
                    replace(
                        polar_mid_flex,
                        cd0=polar_mid_flex.cd0 * 1.15,
                        cd0_friction_ref=(polar_mid_flex.cd0_friction_ref * 1.15) if polar_mid_flex.cd0_friction_ref is not None else None,
                        cd0_form_ref=(polar_mid_flex.cd0_form_ref * 1.15) if polar_mid_flex.cd0_form_ref is not None else None,
                        cl_alpha=polar_mid_flex.cl_alpha * 0.92,
                        cm0=polar_mid_flex.cm0 + 0.015,
                        cl_roll0=polar_mid_flex.cl_roll0 - 0.0035,
                        cn_yaw0=polar_mid_flex.cn_yaw0 - 0.0015,
                    )
                )
                speeds.append(self.MID_SPEED_MPS)
                pitches.append(self.LAUNCH_PITCH_DEG + 2.0)
                rolls.append(-4.0)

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
            pert_b_neg = pert_b_pos if is_sym_hf else _summary_to_metric(self.MID_SPEED_MPS, summaries[4])
            worst_pert = min(
                pert_a.deterministic_score,
                pert_b_pos.deterministic_score,
                pert_b_neg.deterministic_score,
            )
            w = self.perturbation_weight
            pert_gate = 0.15 if worst_pert <= 0.0 else 1.0
            composite = ((1.0 - w) * nominal_score + w * worst_pert) * stiff_factor * stab_factor * pert_gate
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
            "static_stability_factor": float(stab_factor),
            "static_margin_norm": float(0.5 * (polar_low.static_margin_norm + polar_mid.static_margin_norm)),
            "high_fidelity_lattice": f"{n_span}x{n_chord}",
        }
        return res
