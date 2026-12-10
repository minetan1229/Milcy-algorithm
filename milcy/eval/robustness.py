"""Stage 4 multi-dimensional robustness stress-test evaluator (16-flight single batch on CPU/GPU)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional

from milcy.aero.benchmark import DeterministicFlightBenchmark, static_pitch_stability_factor
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import AircraftCandidate, RobustnessReport
from milcy.origami.adapter import validate_tier0

STAGE4_DEFAULT_N_SPAN: int = 12
STAGE4_DEFAULT_N_CHORD: int = 6


def derive_stage4_flight_seeds(seed: int, count: int = 16) -> List[int]:
    """Derive deterministic, disjoint per-flight seeds so adjacent experiment seeds do not overlap."""
    base = int(seed)
    return [int((base * 1009 + i * 37) & 0x7FFFFFFF) for i in range(int(count))]


class RobustnessEvaluator:
    """Stress-tests top elites under Dryden turbulence, throw jitter, and high-pitch climb.

    All 16 stress-test flights (5 Dryden seeds + 4 launch jitters + 1 high-pitch climb + 2 fold asymmetry + 2 CG shift + 2 combined disturbance)
    are executed in a single vectorized / GPU batch call via ``simulate_batch``.
    """

    def __init__(
        self,
        benchmark: Optional[DeterministicFlightBenchmark] = None,
        sim: Optional[LightweightFlight6DoF] = None,
        duration_s: Optional[float] = None,
        dt: Optional[float] = None,
        device: str = "auto",
        n_span: int = STAGE4_DEFAULT_N_SPAN,
        n_chord: int = STAGE4_DEFAULT_N_CHORD,
        apply_stiffness_penalty: bool = False,
        speed_specific_flex: bool = False,
    ) -> None:
        default_dur = 6.0 if duration_s is None else float(duration_s)
        default_dt = 0.002 if dt is None else float(dt)
        self.benchmark = benchmark or DeterministicFlightBenchmark(duration_s=default_dur, dt=default_dt, device=device)
        self.sim = sim or self.benchmark.sim
        self.duration_s = float(self.benchmark.duration_s) if duration_s is None else float(duration_s)
        self.dt = float(self.benchmark.dt) if dt is None else float(dt)
        self.n_span = int(n_span)
        self.n_chord = int(n_chord)
        self.apply_stiffness_penalty = bool(apply_stiffness_penalty)
        self.speed_specific_flex = bool(speed_specific_flex)

    def evaluate(self, candidate: AircraftCandidate, seed: int = 42) -> RobustnessReport:
        """Run all 16 stress tests in a single vectorized/GPU batch."""
        geom = candidate.geometry
        if candidate.metadata.get("tier0_valid") is False:
            return RobustnessReport(
                candidate_id=candidate.candidate_id,
                dryden_survival_rate=0.0,
                dryden_mean_hangtime_s=0.0,
                jitter_robustness_score=0.0,
                high_pitch_recovery_rate=0.0,
                overall_robustness_score=0.0,
                details={"error": "tier0_invalid"},
            )
        if geom is None:
            return RobustnessReport(
                candidate_id=candidate.candidate_id,
                dryden_survival_rate=0.0,
                dryden_mean_hangtime_s=0.0,
                jitter_robustness_score=0.0,
                high_pitch_recovery_rate=0.0,
                overall_robustness_score=0.0,
                details={"error": "missing_geometry"},
            )
        if candidate.metadata.get("tier0_valid") is not True:
            tier0_ok, tier0_reasons = validate_tier0(candidate)
            if not tier0_ok:
                return RobustnessReport(
                    candidate_id=candidate.candidate_id,
                    dryden_survival_rate=0.0,
                    dryden_mean_hangtime_s=0.0,
                    jitter_robustness_score=0.0,
                    high_pitch_recovery_rate=0.0,
                    overall_robustness_score=0.0,
                    details={"error": "tier0_invalid", "reasons": list(tier0_reasons)},
                )

        try:
            polar = self.benchmark.build_polar(
                candidate, speed_mps=8.0, n_span=self.n_span, n_chord=self.n_chord
            )
        except TypeError:
            polar = self.benchmark.build_polar(candidate, speed_mps=8.0)
        if not polar.valid:
            return RobustnessReport(
                candidate_id=candidate.candidate_id,
                dryden_survival_rate=0.0,
                dryden_mean_hangtime_s=0.0,
                jitter_robustness_score=0.0,
                high_pitch_recovery_rate=0.0,
                overall_robustness_score=0.0,
                details={"error": "degenerate_vlm_mesh"},
            )

        tip_ratio, flex_dih_deg, stiff_factor, foreshorten_eff = self.benchmark.compute_aeroelastic_flex_detailed(
            candidate, polar, speed_mps=10.0
        )
        if not (
            math.isfinite(tip_ratio)
            and math.isfinite(flex_dih_deg)
            and math.isfinite(stiff_factor)
            and stiff_factor > 0.0
            and tip_ratio <= 0.60
        ):
            return RobustnessReport(
                candidate_id=candidate.candidate_id,
                dryden_survival_rate=0.0,
                dryden_mean_hangtime_s=0.0,
                jitter_robustness_score=0.0,
                high_pitch_recovery_rate=0.0,
                overall_robustness_score=0.0,
                details={
                    "error": "aeroelastic_buckled",
                    "aeroelastic_tip_ratio": float(tip_ratio),
                    "stiffness_factor": float(stiff_factor),
                },
            )
        cl_beta_flex = (
            max(-0.60, min(0.20, float(polar.cl_beta) - 0.8 * math.radians(flex_dih_deg)))
            if polar.cl_beta is not None
            else None
        )
        polar_flex = replace(
            polar,
            dihedral_deg=polar.dihedral_deg + flex_dih_deg,
            cl_beta=cl_beta_flex,
            cd0=polar.cd0 + 0.004 * min(tip_ratio, 0.5),
            induced_k=polar.induced_k / foreshorten_eff,
        )
        # Realistic hand-fold asymmetry perturbations (~1-1.5 deg L/R elevon mismatch; right-hand +Y-up adverse yaw has same sign as roll)
        polar_asym_pos = replace(polar, cl_roll0=polar.cl_roll0 + 0.0025, cn_yaw0=polar.cn_yaw0 + 0.0006)
        polar_asym_neg = replace(polar, cl_roll0=polar.cl_roll0 - 0.0025, cn_yaw0=polar.cn_yaw0 - 0.0006)
        # Physics-scaled CG shift perturbations (+/- 4mm clip/fold shift):
        #   dCm_alpha = (dx_cg / c_ref) * CL_alpha,  dCm0 = (dx_cg / c_ref) * CL0
        dx_cg_m = 0.004
        c_ref_safe = max(float(polar.ref_chord_m), 0.05)
        d_cm_alpha = (dx_cg_m / c_ref_safe) * float(polar.cl_alpha)
        d_cm0 = (dx_cg_m / c_ref_safe) * float(polar.cl0)
        cm_a_aft = polar.cm_alpha + d_cm_alpha
        cm_a_fwd = polar.cm_alpha - d_cm_alpha
        sm_aft = -cm_a_aft / max(float(polar.cl_alpha), 0.2)
        sm_fwd = -cm_a_fwd / max(float(polar.cl_alpha), 0.2)
        sm_aft_norm = float(max(0.0, min(1.0, sm_aft / 0.30))) if sm_aft > 0.0 else 0.0
        sm_fwd_norm = float(max(0.0, min(1.0, sm_fwd / 0.30))) if sm_fwd > 0.0 else 0.0
        polar_cg_aft = replace(polar, cm_alpha=cm_a_aft, cm0=polar.cm0 + d_cm0, static_margin_norm=sm_aft_norm)
        polar_cg_fwd = replace(polar, cm_alpha=cm_a_fwd, cm0=polar.cm0 - d_cm0, static_margin_norm=sm_fwd_norm)

        # Batch layout (16 flights):
        # [0..4]=Dryden(5, incl. vertical draft), [5..8]=LaunchJitter(4, incl. speed/pitch spread),
        # [9]=HighPitch(1), [10..11]=FoldAsymmetry(2), [12..13]=CGShift(2), [14..15]=CombinedDisturbance(2)
        def _flex_for_speed(v_mps: float):
            tr, fd, _, fe = self.benchmark.compute_aeroelastic_flex_detailed(candidate, polar, speed_mps=v_mps)
            cb = max(-0.60, min(0.20, float(polar.cl_beta) - 0.8 * math.radians(fd))) if polar.cl_beta is not None else None
            return replace(polar, dihedral_deg=polar.dihedral_deg + fd, cl_beta=cb, cd0=polar.cd0 + 0.004 * min(tr, 0.5), induced_k=polar.induced_k / max(fe, 0.5))

        polar_flex_60 = _flex_for_speed(6.0) if self.speed_specific_flex else polar
        polar_flex_105 = _flex_for_speed(10.5) if self.speed_specific_flex else polar_flex
        polar_flex_80 = _flex_for_speed(8.0) if self.speed_specific_flex else polar_flex
        polar_flex_90 = _flex_for_speed(9.0) if self.speed_specific_flex else polar_flex
        polars = (
            [polar] * 5
            + [polar_flex_60, polar, polar_flex_105, polar_flex_80]
            + [polar_flex_90]
            + [polar_asym_pos, polar_asym_neg]
            + [polar_cg_aft, polar_cg_fwd]
            + [polar_asym_pos, polar_asym_neg]
        )
        masses = [geom.mass_kg] * 16
        speeds = [8.0] * 5 + [6.0, 8.0, 10.5, 8.0] + [9.0] + [8.0, 8.0] + [8.0, 8.0] + [8.0, 8.0]
        pitches = [0.0] * 5 + [-4.0, 4.0, 0.0, 0.0] + [18.0] + [0.0, 0.0] + [0.0, 0.0] + [-3.0, -3.0]
        rolls = [0.0] * 5 + [5.0, -5.0, 5.0, -5.0] + [0.0] + [2.0, -2.0] + [0.0, 0.0] + [4.0, -4.0]
        yaws = [0.0] * 5 + [-3.0, 3.0, 3.0, -3.0] + [0.0] + [0.0, 0.0] + [0.0, 0.0] + [-2.0, 2.0]
        winds = [
            (-1.5, 0.25, 1.3),
            (-1.5, -0.25, -1.3),
            (1.2, 0.20, 1.0),
            (1.2, -0.20, -1.0),
            (0.0, 0.0, 1.5),
        ] + [(0.0, 0.0, 0.0)] * 5 + [
            (-0.6, 0.0, 0.5),
            (-0.6, 0.0, -0.5),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-0.8, -0.2, 0.8),
            (-0.8, -0.2, -0.8),
        ]
        gusts = [0.8] * 5 + [0.0] * 5 + [0.3, 0.3, 0.2, 0.2, 0.6, 0.6]
        seeds = derive_stage4_flight_seeds(seed, 16)

        results = self.sim.simulate_batch(
            polars=polars,
            masses_kg=masses,
            launch_speeds_mps=speeds,
            launch_pitches_deg=pitches,
            launch_rolls_deg=rolls,
            launch_yaws_deg=yaws,
            launch_altitudes_m=[1.5] * 16,
            duration_s=self.duration_s,
            dt=self.dt,
            winds_mps=winds,
            gust_intensities=gusts,
            seeds=seeds,
            inertias_kg_m2=[geom.inertia_kg_m2] * 16,
            inertia_products_kg_m2=[geom.inertia_products_kg_m2] * 16,
        )

        # 1. Dryden turbulence (indices 0..4)
        dryden_survived = 0
        dryden_times: List[float] = []
        for r in results[0:5]:
            if (
                not r.diverged
                and not r.crashed
                and r.flight_time_s >= 1.2
                and r.distance_m >= 3.0
                and r.steady_glide_fraction >= 0.25
            ):
                dryden_survived += 1
            dryden_times.append(r.flight_time_s)
        dryden_rate = dryden_survived / 5.0
        dryden_mean_t = sum(dryden_times) / 5.0

        def _flight_quality(r: object) -> float:
            if getattr(r, "diverged", True) or getattr(r, "crashed", True) or getattr(r, "flight_time_s", 0.0) < 1.0 or getattr(r, "distance_m", 0.0) < 2.5:
                return 0.0
            return float(getattr(r, "stability", 0.0)) * float(getattr(r, "steady_glide_fraction", 0.0))

        # 2. Launch perturbation jitter (indices 5..8)
        jitter_score = sum(_flight_quality(r) for r in results[5:9]) / 4.0

        # 3. High-pitch launch recovery (index 9)
        r_hi = results[9]
        if r_hi.diverged or r_hi.flight_time_s < 1.2:
            hi_recovery = 0.0
        elif r_hi.crashed:
            # Soften binary 0<->1 touchdown cliff when the airframe glides stably (>=5m) before a steep landing
            hi_recovery = (
                0.35 * max(0.0, min(1.0, r_hi.steady_glide_fraction))
                if r_hi.distance_m >= 5.0
                else 0.0
            )
        else:
            hi_recovery = max(0.0, min(1.0, r_hi.steady_glide_fraction))

        # 4. Real-world manufacturing & combined disturbances (indices 10..15)
        fold_asym_score = sum(_flight_quality(r) for r in results[10:12]) / 2.0
        cg_shift_score = sum(_flight_quality(r) for r in results[12:14]) / 2.0
        combined_score = sum(_flight_quality(r) for r in results[14:16]) / 2.0
        real_world_score = 0.35 * fold_asym_score + 0.35 * cg_shift_score + 0.30 * combined_score

        stab_gate = static_pitch_stability_factor(polar.cm_alpha, cl_alpha=polar.cl_alpha, cn_beta=polar.cn_beta, cl_beta=polar.cl_beta)
        overall_base = (
            0.30 * dryden_rate
            + 0.25 * jitter_score
            + 0.15 * hi_recovery
            + 0.30 * real_world_score
        ) * stab_gate
        overall_penalized = overall_base * stiff_factor
        overall = overall_penalized if self.apply_stiffness_penalty else overall_base
        return RobustnessReport(
            candidate_id=candidate.candidate_id,
            dryden_survival_rate=float(dryden_rate),
            dryden_mean_hangtime_s=float(dryden_mean_t),
            jitter_robustness_score=float(jitter_score),
            high_pitch_recovery_rate=float(hi_recovery),
            overall_robustness_score=float(overall),
            details={
                "panel_count": polar.panel_count,
                "static_margin_norm": polar.static_margin_norm,
                "cm_alpha": polar.cm_alpha,
                "static_stability_factor": stab_gate,
                "stiffness_factor": stiff_factor,
                "stiffness_penalty_applied": self.apply_stiffness_penalty,
                "overall_with_stiffness_penalty": float(overall_penalized),
                "speed_specific_flex": self.speed_specific_flex,
                "induced_k_flex": float(polar_flex.induced_k),
                "fold_asymmetry_score": float(fold_asym_score),
                "cg_shift_score": float(cg_shift_score),
                "combined_disturbance_score": float(combined_score),
                "lattice": f"{self.n_span}x{self.n_chord}",
                "backend": self.sim.backend.name,
            },
        )

    def evaluate_candidate(self, candidate: AircraftCandidate, seed: int = 42) -> RobustnessReport:
        """Protocol-compliant alias for ``evaluate``."""
        return self.evaluate(candidate, seed=seed)
