"""Deterministic 6-DoF horizontal flight benchmark powered by 3D Mesh VLM."""

from __future__ import annotations

from typing import Optional

from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import VLMPolar, VLMSolver
from milcy.interfaces import (
    SPEED_LOW_MPS,
    SPEED_MID_MPS,
    AircraftCandidate,
    BehaviorDescriptor,
    EvaluationMetric,
    FlightBenchmarkResult,
)
from milcy.origami.genome import fold_genome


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


class DeterministicFlightBenchmark:
    """Zero-wind, fixed-launch horizontal benchmark using 3D Mesh VLM + Lightweight 6DoF."""

    LOW_SPEED_MPS = SPEED_LOW_MPS
    MID_SPEED_MPS = SPEED_MID_MPS
    LAUNCH_ALTITUDE_M = 1.5
    LAUNCH_PITCH_DEG = 0.0

    def __init__(
        self,
        duration_s: float = 6.0,
        dt: float = 0.002,
        vlm_solver: Optional[VLMSolver] = None,
        flight_sim: Optional[LightweightFlight6DoF] = None,
    ) -> None:
        self.duration_s = float(duration_s)
        self.dt = float(dt)
        self.vlm = vlm_solver or VLMSolver()
        self.sim = flight_sim or LightweightFlight6DoF()

    def build_polar(self, candidate: AircraftCandidate, speed_mps: float = 8.0) -> VLMPolar:
        """Compute VLMPolar directly from candidate's folded 3D origami faces.

        Elevon folds are already encoded in ``folded.faces`` by
        ``ParametricOrigamiCompiler``, so ``elevon_deg=0.0`` is passed to
        ``VLMSolver.evaluate_mesh`` to prevent double-counting.
        """
        geom = candidate.geometry
        if geom is None:
            raise ValueError("Candidate has no compiled AirframeGeometry")

        folded = fold_genome(candidate.raw_genome, paper_gsm=float(candidate.config.paper_gsm))
        return self.vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=speed_mps,
            elevon_deg=0.0,
            dihedral_deg=float(candidate.config.wing.dihedral_deg),
        )

    def _run_point(self, polar: VLMPolar, mass_kg: float, speed_mps: float) -> EvaluationMetric:
        res = self.sim.simulate(
            polar=polar,
            mass_kg=mass_kg,
            launch_speed_mps=speed_mps,
            launch_pitch_deg=self.LAUNCH_PITCH_DEG,
            launch_altitude_m=self.LAUNCH_ALTITUDE_M,
            duration_s=self.duration_s,
            dt=self.dt,
        )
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
        )

    def evaluate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
        """Evaluate candidate at low (6.0 m/s) and mid (10.0 m/s) horizontal launch speeds."""
        geom = candidate.geometry
        if geom is None or not candidate.metadata.get("tier0_valid", False):
            return FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS),
                composite_score=0.0,
                valid=False,
                rejection_reason="Tier 0 invalid or missing geometry",
            )

        polar = self.build_polar(candidate, speed_mps=8.0)
        if not polar.valid:
            return FlightBenchmarkResult(
                low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="degenerate_mesh"),
                mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="degenerate_mesh"),
                composite_score=0.0,
                valid=False,
                rejection_reason="Degenerate mesh with insufficient lifting VLM panels",
            )

        low_m = self._run_point(polar, geom.mass_kg, self.LOW_SPEED_MPS)
        mid_m = self._run_point(polar, geom.mass_kg, self.MID_SPEED_MPS)

        if low_m.diverged or mid_m.diverged:
            return FlightBenchmarkResult(
                low_speed=low_m,
                mid_speed=mid_m,
                composite_score=0.0,
                valid=False,
                rejection_reason="Flight diverged",
            )

        # Anti-cheat deterministic_score from interfaces.py (0 on crash, ground-skim & roll penalties)
        composite = 0.5 * (low_m.deterministic_score + mid_m.deterministic_score)

        area = max(geom.planform_area_m2 or geom.wing_area_m2, 1e-4)
        candidate.descriptor = BehaviorDescriptor(
            wing_loading_kg_m2=geom.mass_kg / area,
            static_stability=polar.static_margin_norm,
            aspect_ratio=geom.planform_aspect_ratio or geom.aspect_ratio,
        )
        candidate.metadata["vlm_polar"] = {
            "cl0": polar.cl0,
            "cl_alpha": polar.cl_alpha,
            "cm0": polar.cm0,
            "cm_alpha": polar.cm_alpha,
            "cd0": polar.cd0,
            "induced_k": polar.induced_k,
            "cl_roll0": polar.cl_roll0,
            "cn_yaw0": polar.cn_yaw0,
            "panel_count": polar.panel_count,
        }

        result = FlightBenchmarkResult(
            low_speed=low_m,
            mid_speed=mid_m,
            composite_score=float(composite),
            valid=True,
        )
        candidate.benchmark = result
        return result

    def evaluate_candidate(self, candidate: AircraftCandidate) -> FlightBenchmarkResult:
        return self.evaluate(candidate)
