"""Stage 4 multi-dimensional robustness stress-test evaluator (10-flight single batch on CPU/GPU)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import List, Optional

from milcy.aero.benchmark import DeterministicFlightBenchmark, static_pitch_stability_factor
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import AircraftCandidate, RobustnessReport


class RobustnessEvaluator:
    """Stress-tests top elites under 1st-order OU gust turbulence, throw jitter, and high-pitch climb.

    All 10 stress-test flights (5 OU gust seeds + 4 launch jitters + 1 high-pitch climb)
    are executed in a single vectorized / GPU batch call via ``simulate_batch`` with
    Stage-consistent aeroelastic wing flex and full 3x3 inertia tensors.
    """

    def __init__(
        self,
        benchmark: Optional[DeterministicFlightBenchmark] = None,
        sim: Optional[LightweightFlight6DoF] = None,
        duration_s: Optional[float] = None,
        dt: Optional[float] = None,
        device: str = "auto",
        n_span: int = 8,
        n_chord: int = 4,
    ) -> None:
        default_dur = 6.0 if duration_s is None else float(duration_s)
        default_dt = 0.002 if dt is None else float(dt)
        self.benchmark = benchmark or DeterministicFlightBenchmark(duration_s=default_dur, dt=default_dt, device=device)
        self.sim = sim or self.benchmark.sim
        self.duration_s = float(self.benchmark.duration_s) if duration_s is None else float(duration_s)
        self.dt = float(self.benchmark.dt) if dt is None else float(dt)
        self.n_span = int(n_span)
        self.n_chord = int(n_chord)

    def evaluate(self, candidate: AircraftCandidate, seed: int = 42) -> RobustnessReport:
        """Run all 10 stress tests in a single vectorized/GPU batch."""
        geom = candidate.geometry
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

        # Apply Stage-consistent aeroelastic wing flex for 8 m/s (gust+jitter) and 9 m/s (high-pitch)
        tip8, dih8, stiff8 = self.benchmark.compute_aeroelastic_flex(candidate, polar, speed_mps=8.0)
        cl_b8 = (
            max(-0.60, min(0.15, float(polar.cl_beta) - 0.8 * math.radians(dih8)))
            if polar.cl_beta is not None
            else None
        )
        polar_8 = replace(
            polar,
            dihedral_deg=polar.dihedral_deg + dih8,
            cl_beta=cl_b8,
            cd0=polar.cd0 + 0.004 * min(tip8, 0.5),
        )
        tip9, dih9, stiff9 = self.benchmark.compute_aeroelastic_flex(candidate, polar, speed_mps=9.0)
        cl_b9 = (
            max(-0.60, min(0.15, float(polar.cl_beta) - 0.8 * math.radians(dih9)))
            if polar.cl_beta is not None
            else None
        )
        polar_9 = replace(
            polar,
            dihedral_deg=polar.dihedral_deg + dih9,
            cl_beta=cl_b9,
            cd0=polar.cd0 + 0.004 * min(tip9, 0.5),
        )

        # Batch layout: [0..4]=OU Gust(5), [5..8]=Jitter(4), [9]=HighPitch(1)
        polars = [polar_8] * 9 + [polar_9]
        masses = [geom.mass_kg] * 10
        speeds = [8.0] * 9 + [9.0]
        pitches = [0.0] * 9 + [18.0]
        rolls = [0.0] * 5 + [5.0, -5.0, 5.0, -5.0] + [0.0]
        yaws = [0.0] * 5 + [-3.0, 3.0, 3.0, -3.0] + [0.0]
        winds = [
            (-1.5, 0.0, 1.3),
            (-1.5, 0.0, -1.3),
            (1.2, 0.0, 1.0),
            (1.2, 0.0, -1.0),
            (0.0, 0.0, 1.5),
        ] + [(0.0, 0.0, 0.0)] * 5
        gusts = [0.8] * 5 + [0.0] * 5
        seeds = [seed + i for i in range(5)] + [seed] * 5

        results = self.sim.simulate_batch(
            polars=polars,
            masses_kg=masses,
            launch_speeds_mps=speeds,
            launch_pitches_deg=pitches,
            launch_rolls_deg=rolls,
            launch_yaws_deg=yaws,
            launch_altitudes_m=[1.5] * 10,
            duration_s=self.duration_s,
            dt=self.dt,
            winds_mps=winds,
            gust_intensities=gusts,
            seeds=seeds,
            inertias_kg_m2=[geom.inertia_kg_m2] * 10,
            inertia_tensors_kg_m2=[geom.inertia_tensor_kg_m2] * 10,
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

        # 2. Launch perturbation jitter (indices 5..8)
        jitter_scores: List[float] = []
        for r in results[5:9]:
            if r.diverged or r.crashed or r.flight_time_s < 1.0 or r.distance_m < 2.5:
                jitter_scores.append(0.0)
            else:
                jitter_scores.append(r.stability * r.steady_glide_fraction)
        jitter_score = sum(jitter_scores) / 4.0

        # 3. High-pitch launch recovery (index 9)
        r_hi = results[9]
        if r_hi.diverged or r_hi.crashed or r_hi.flight_time_s < 1.2:
            hi_recovery = 0.0
        else:
            hi_recovery = max(0.0, min(1.0, r_hi.steady_glide_fraction))

        stab_gate = static_pitch_stability_factor(polar.cm_alpha, cl_alpha=polar.cl_alpha, cn_beta=polar.cn_beta, cl_beta=polar.cl_beta)
        overall = (0.4 * dryden_rate + 0.35 * jitter_score + 0.25 * hi_recovery) * stab_gate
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
                "lattice": f"{self.n_span}x{self.n_chord}",
                "backend": self.sim.backend.name,
            },
        )

    def evaluate_candidate(self, candidate: AircraftCandidate, seed: int = 42) -> RobustnessReport:
        """Protocol-compliant alias for ``evaluate``."""
        return self.evaluate(candidate, seed=seed)
