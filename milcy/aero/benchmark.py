"""Deterministic 6-DoF horizontal flight benchmark powered by 3D Mesh VLM (CPU/GPU batch)."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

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


def _summary_to_metric(speed_mps: float, res: FlightSummary) -> EvaluationMetric:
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

    def build_polar(self, candidate: AircraftCandidate, speed_mps: float = 8.0) -> VLMPolar:
        """Compute (or reuse cached) VLMPolar directly from candidate's folded 3D origami faces."""
        geom = candidate.geometry
        if geom is None:
            raise ValueError("Candidate has no compiled AirframeGeometry")

        cached = getattr(candidate, "_vlm_polar_cache", None)
        if cached is not None and cached[0] == (candidate.config, float(speed_mps)):
            return cached[1]

        folded = getattr(candidate, "_folded_cache", None)
        if folded is None:
            folded = fold_genome(candidate.raw_genome, paper_gsm=float(candidate.config.paper_gsm))
            setattr(candidate, "_folded_cache", folded)

        polar = self.vlm.evaluate_mesh(
            faces=folded.faces,
            cg_m=geom.cg_m,
            ref_area_m2=geom.planform_area_m2 or geom.wing_area_m2,
            ref_chord_m=geom.chord_m,
            ref_span_m=geom.wingspan_m,
            speed_mps=speed_mps,
            elevon_deg=0.0,
            dihedral_deg=float(candidate.config.wing.dihedral_deg),
        )
        setattr(candidate, "_vlm_polar_cache", ((candidate.config, float(speed_mps)), polar))
        return polar

    def evaluate_batch(self, candidates: Sequence[AircraftCandidate]) -> List[FlightBenchmarkResult]:
        """Evaluate multiple candidates simultaneously in one vectorized/GPU 6-DoF batch."""
        results: List[Optional[FlightBenchmarkResult]] = [None] * len(candidates)
        use_pert = self.perturbation_weight > 0.0
        stride = 4 if use_pert else 2
        batch_indices: List[int] = []
        batch_polars: List[VLMPolar] = []
        batch_masses: List[float] = []
        batch_inertias: List[Optional[Tuple[float, float, float]]] = []
        batch_speeds: List[float] = []
        batch_pitches: List[float] = []
        batch_rolls: List[float] = []

        for idx, cand in enumerate(candidates):
            geom = cand.geometry
            if geom is None or not cand.metadata.get("tier0_valid", False):
                results[idx] = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason="Tier 0 invalid or missing geometry",
                )
                continue
            polar = self.build_polar(cand, speed_mps=8.0)
            if not polar.valid:
                results[idx] = FlightBenchmarkResult(
                    low_speed=_rejected_metric(self.LOW_SPEED_MPS, status="degenerate_mesh"),
                    mid_speed=_rejected_metric(self.MID_SPEED_MPS, status="degenerate_mesh"),
                    composite_score=0.0,
                    valid=False,
                    rejection_reason="Degenerate mesh with insufficient lifting VLM panels",
                )
                continue
            batch_indices.append(idx)
            # Nominal low-speed & mid-speed flights
            batch_polars.extend([polar, polar])
            batch_masses.extend([geom.mass_kg, geom.mass_kg])
            batch_inertias.extend([geom.inertia_kg_m2, geom.inertia_kg_m2])
            batch_speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS])
            batch_pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG])
            batch_rolls.extend([0.0, 0.0])

            if use_pert:
                # Direction 2: Physics-model & fold-error perturbation ensemble (worst-case gate)
                polar_drag_stall = replace(
                    polar,
                    cd0=polar.cd0 * 1.20,
                    cl_alpha=polar.cl_alpha * 0.90,
                    stall_alpha_deg=max(8.0, polar.stall_alpha_deg - 2.5),
                    cm0=polar.cm0 - 0.015,
                )
                polar_trim_jitter = replace(
                    polar,
                    cd0=polar.cd0 * 1.15,
                    cl_alpha=polar.cl_alpha * 0.92,
                    cm0=polar.cm0 + 0.015,
                )
                batch_polars.extend([polar_drag_stall, polar_trim_jitter])
                batch_masses.extend([geom.mass_kg, geom.mass_kg])
                batch_inertias.extend([geom.inertia_kg_m2, geom.inertia_kg_m2])
                batch_speeds.extend([self.LOW_SPEED_MPS, self.MID_SPEED_MPS])
                batch_pitches.extend([self.LAUNCH_PITCH_DEG, self.LAUNCH_PITCH_DEG + 2.0])
                batch_rolls.extend([0.0, 4.0])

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
            )
            for k, idx in enumerate(batch_indices):
                cand = candidates[idx]
                geom = cand.geometry
                assert geom is not None
                base = stride * k
                polar = batch_polars[base]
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
                else:
                    nominal_score = 0.5 * (low_m.deterministic_score + mid_m.deterministic_score)
                    if use_pert:
                        pert_a = _summary_to_metric(self.LOW_SPEED_MPS, summaries[base + 2])
                        pert_b = _summary_to_metric(self.MID_SPEED_MPS, summaries[base + 3])
                        worst_pert = min(pert_a.deterministic_score, pert_b.deterministic_score)
                        w = self.perturbation_weight
                        composite = (1.0 - w) * nominal_score + w * worst_pert
                    else:
                        worst_pert = nominal_score
                        composite = nominal_score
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
