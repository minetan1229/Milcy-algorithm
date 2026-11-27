"""Stage 4 multi-dimensional robustness stress-test evaluator (VLM + Lightweight 6DoF)."""

from __future__ import annotations

from typing import Dict, List, Optional

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.interfaces import AircraftCandidate, RobustnessReport


class RobustnessEvaluator:
    """Stress-tests top elites under Dryden turbulence, throw jitter, and high-pitch climb."""

    def __init__(
        self,
        benchmark: Optional[DeterministicFlightBenchmark] = None,
        sim: Optional[LightweightFlight6DoF] = None,
        duration_s: float = 6.0,
        dt: float = 0.015,
    ) -> None:
        self.benchmark = benchmark or DeterministicFlightBenchmark(duration_s=duration_s, dt=dt)
        self.sim = sim or LightweightFlight6DoF()
        self.duration_s = float(duration_s)
        self.dt = float(dt)

    def evaluate(self, candidate: AircraftCandidate, seed: int = 42) -> RobustnessReport:
        """Run Dryden wind, launch jitter, and high-pitch recovery stress tests."""
        geom = candidate.geometry
        if geom is None:
            return RobustnessReport(candidate_id=candidate.candidate_id)

        polar = self.benchmark.build_polar(candidate, speed_mps=8.0)

        # 1. Dryden turbulence (5 seeds, 2 m/s cross/headwind + 0.8 gust)
        dryden_survived = 0
        dryden_times: List[float] = []
        for idx in range(5):
            r = self.sim.simulate(
                polar=polar,
                mass_kg=geom.mass_kg,
                launch_speed_mps=8.0,
                launch_altitude_m=1.5,
                duration_s=self.duration_s,
                dt=self.dt,
                wind_mps=(-1.5, 0.0, 1.3),
                gust_intensity=0.8,
                seed=seed + idx,
            )
            if not r.diverged and not r.crashed:
                dryden_survived += 1
            dryden_times.append(r.flight_time_s)
        dryden_rate = dryden_survived / 5.0
        dryden_mean_t = sum(dryden_times) / max(len(dryden_times), 1)

        # 2. Launch perturbation jitter (roll +/-5 deg, yaw -/+3 deg)
        jitter_scores: List[float] = []
        for roll_d, yaw_d in ((5.0, -3.0), (-5.0, 3.0), (5.0, 3.0), (-5.0, -3.0)):
            r = self.sim.simulate(
                polar=polar,
                mass_kg=geom.mass_kg,
                launch_speed_mps=8.0,
                launch_roll_deg=roll_d,
                launch_yaw_deg=yaw_d,
                launch_altitude_m=1.5,
                duration_s=self.duration_s,
                dt=self.dt,
            )
            jitter_scores.append(0.0 if r.diverged else r.stability)
        jitter_score = sum(jitter_scores) / max(len(jitter_scores), 1)

        # 3. High-pitch launch recovery (18 deg climb)
        r_hi = self.sim.simulate(
            polar=polar,
            mass_kg=geom.mass_kg,
            launch_speed_mps=9.0,
            launch_pitch_deg=18.0,
            launch_altitude_m=1.5,
            duration_s=self.duration_s,
            dt=self.dt,
        )
        hi_recovery = 0.0 if (r_hi.diverged or r_hi.crashed) else max(0.0, min(1.0, r_hi.steady_glide_fraction + 0.3))

        overall = 0.4 * dryden_rate + 0.35 * jitter_score + 0.25 * hi_recovery
        return RobustnessReport(
            candidate_id=candidate.candidate_id,
            dryden_survival_rate=float(dryden_rate),
            dryden_mean_hangtime_s=float(dryden_mean_t),
            jitter_robustness_score=float(jitter_score),
            high_pitch_recovery_rate=float(hi_recovery),
            overall_robustness_score=float(overall),
            details={"panel_count": polar.panel_count, "static_margin_norm": polar.static_margin_norm},
        )
