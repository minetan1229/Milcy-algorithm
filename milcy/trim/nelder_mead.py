"""Stage 3: Bounded Nelder-Mead local continuous parameter optimization."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from milcy.interfaces import (
    AircraftCandidate,
    ParametricOrigamiConfig,
    ParametricWingSpec,
    TrimResult,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.aero.benchmark import DeterministicFlightBenchmark


def _clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))


def estimate_analytical_trim_elevon_deg(
    polar: object,
    mass_kg: float,
    current_elevon_deg: float = 0.0,
    speed_mps: float = 8.0,
    elevon_bounds: Tuple[float, float] = (-4.0, 8.0),
    cm_delta_e_per_deg: float = 0.012,
    rho: float = 1.225,
    gravity: float = 9.80665,
) -> float:
    """Analytically invert Cm(alpha_trim) = 0 at steady-glide CL to seed elevon trim."""
    s_ref = max(float(getattr(polar, "ref_area_m2", 0.02)), 1.0e-4)
    cl_alpha = max(float(getattr(polar, "cl_alpha", 2.0)), 0.3)
    cl0 = float(getattr(polar, "cl0", 0.0))
    cl_max = max(float(getattr(polar, "cl_max", 0.9)), 0.2)
    cm0 = float(getattr(polar, "cm0", 0.0))
    cm_alpha = float(getattr(polar, "cm_alpha", -0.2))

    q_dyn = 0.5 * rho * max(speed_mps, 1.0) ** 2
    cl_req = _clamp((max(mass_kg, 1.0e-4) * gravity) / (q_dyn * s_ref), 0.05, 0.85 * cl_max)
    alpha_trim_rad = (cl_req - cl0) / cl_alpha
    cm_at_trim = cm0 + cm_alpha * alpha_trim_rad
    # Upward elevon reflex (+deg) produces positive nose-up Cm -> delta_e = -Cm / Cm_delta_e
    delta_e = -cm_at_trim / max(cm_delta_e_per_deg, 1.0e-4)
    return _clamp(current_elevon_deg + delta_e, elevon_bounds[0], elevon_bounds[1])


class NelderMeadTrimOptimizer:
    """Bounded Nelder-Mead simplex optimizer with stall-plateau restart."""

    def __init__(
        self,
        adapter: Optional[OrigamiAdapter] = None,
        benchmark: Optional[DeterministicFlightBenchmark] = None,
        max_iter: int = 20,
        elevon_bounds: Tuple[float, float] = (-5.0, 10.0),
        dihedral_bounds: Tuple[float, float] = (0.0, 10.0),
        max_restarts: int = 2,
        cost_tol: float = 1.0e-4,
        param_tol: float = 5.0e-2,
    ) -> None:
        self.adapter = adapter or OrigamiAdapter()
        self.benchmark = benchmark or DeterministicFlightBenchmark()
        self.max_iter = max(1, int(max_iter))
        self.elevon_bounds = elevon_bounds
        self.dihedral_bounds = dihedral_bounds
        self.max_restarts = max(0, int(max_restarts))
        self.cost_tol = float(cost_tol)
        self.param_tol = float(param_tol)

    def _project(self, elevon: float, dihedral: float) -> Tuple[float, float, float]:
        """Project (elevon, dihedral) into box bounds and return smooth violation penalty."""
        e_lo, e_hi = self.elevon_bounds
        d_lo, d_hi = self.dihedral_bounds
        clamped_e = _clamp(elevon, e_lo, e_hi)
        clamped_d = _clamp(dihedral, d_lo, d_hi)
        e_viol = abs(elevon - clamped_e) / max(1.0e-6, e_hi - e_lo)
        d_viol = abs(dihedral - clamped_d) / max(1.0e-6, d_hi - d_lo)
        barrier_penalty = 0.05 * (e_viol * e_viol + d_viol * d_viol)
        return clamped_e, clamped_d, barrier_penalty

    @staticmethod
    def _simplex_geometry(
        simplex: List[Tuple[float, Tuple[float, float], AircraftCandidate]]
    ) -> Tuple[float, float]:
        """Return (diameter, 2D triangle area) of the 3-vertex simplex."""
        p0, p1, p2 = simplex[0][1], simplex[1][1], simplex[2][1]
        d01 = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        d12 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        d20 = math.hypot(p0[0] - p2[0], p0[1] - p2[1])
        diameter = max(d01, d12, d20)
        area = 0.5 * abs(
            (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
        )
        return diameter, area

    def _evaluate_point(
        self,
        elevon: float,
        dihedral: float,
        base_candidate: AircraftCandidate,
    ) -> Tuple[float, Tuple[float, float], AircraftCandidate]:
        """Evaluate projected (elevon, dihedral) and return (cost, feasible_pt, candidate)."""
        clamped_e, clamped_d, barrier_penalty = self._project(elevon, dihedral)
        new_wing = ParametricWingSpec(
            wingspan_ratio=base_candidate.config.wing.wingspan_ratio,
            dihedral_deg=clamped_d,
            elevon_left_deg=clamped_e,
            elevon_right_deg=clamped_e,
            winglet_angle_deg=base_candidate.config.wing.winglet_angle_deg,
            has_winglet=base_candidate.config.wing.has_winglet,
        )
        new_cfg = ParametricOrigamiConfig(
            nose=base_candidate.config.nose,
            keel=base_candidate.config.keel,
            wing=new_wing,
            paper_gsm=base_candidate.config.paper_gsm,
        )
        cand = self.adapter.compile_candidate(
            new_cfg,
            candidate_id=f"{base_candidate.candidate_id}-trim",
        )
        tier0_ok, tier0_reasons = validate_tier0(cand)
        if not tier0_ok or cand.geometry is None or cand.metadata.get("tier0_valid") is False:
            cand.metadata["tier0_valid"] = False
            cand.metadata["tier0_reasons"] = list(tier0_reasons)
            return (1.0 + barrier_penalty, (clamped_e, clamped_d), cand)
        bench = self.benchmark.evaluate_candidate(cand)
        cand.benchmark = bench
        score = (
            bench.composite_score
            if (bench.valid and math.isfinite(bench.composite_score))
            else 0.0
        )
        cost = -score + barrier_penalty
        return cost, (clamped_e, clamped_d), cand

    def _evaluate_points_batch(
        self,
        points: List[Tuple[float, float]],
        base_candidate: AircraftCandidate,
    ) -> List[Tuple[float, Tuple[float, float], AircraftCandidate]]:
        """Evaluate multiple (elevon, dihedral) points in a single batched 6-DoF call."""
        compiled: List[Tuple[float, Tuple[float, float], AircraftCandidate, bool]] = []
        valid_cands: List[AircraftCandidate] = []
        valid_slots: List[int] = []

        for idx, (elevon, dihedral) in enumerate(points):
            clamped_e, clamped_d, barrier_penalty = self._project(elevon, dihedral)
            new_wing = ParametricWingSpec(
                wingspan_ratio=base_candidate.config.wing.wingspan_ratio,
                dihedral_deg=clamped_d,
                elevon_left_deg=clamped_e,
                elevon_right_deg=clamped_e,
                winglet_angle_deg=base_candidate.config.wing.winglet_angle_deg,
                has_winglet=base_candidate.config.wing.has_winglet,
            )
            new_cfg = ParametricOrigamiConfig(
                nose=base_candidate.config.nose,
                keel=base_candidate.config.keel,
                wing=new_wing,
                paper_gsm=base_candidate.config.paper_gsm,
            )
            cand = self.adapter.compile_candidate(
                new_cfg,
                candidate_id=f"{base_candidate.candidate_id}-trim",
            )
            tier0_ok, tier0_reasons = validate_tier0(cand)
            if not tier0_ok or cand.geometry is None or cand.metadata.get("tier0_valid") is False:
                cand.metadata["tier0_valid"] = False
                cand.metadata["tier0_reasons"] = list(tier0_reasons)
                compiled.append((1.0 + barrier_penalty, (clamped_e, clamped_d), cand, False))
            else:
                compiled.append((barrier_penalty, (clamped_e, clamped_d), cand, True))
                valid_cands.append(cand)
                valid_slots.append(idx)

        if valid_cands:
            if hasattr(self.benchmark, "evaluate_batch"):
                benches = self.benchmark.evaluate_batch(valid_cands)
            else:
                benches = [self.benchmark.evaluate_candidate(c) for c in valid_cands]
            for slot_idx, cand, bench in zip(valid_slots, valid_cands, benches):
                cand.benchmark = bench
                barrier_penalty, pt, _, _ = compiled[slot_idx]
                score = (
                    bench.composite_score
                    if (bench.valid and math.isfinite(bench.composite_score))
                    else 0.0
                )
                compiled[slot_idx] = (-score + barrier_penalty, pt, cand, True)

        return [(cost, pt, cand) for cost, pt, cand, _ in compiled]

    def _build_simplex(
        self,
        e_center: float,
        d_center: float,
        scale: float,
        base_candidate: AircraftCandidate,
    ) -> List[Tuple[float, Tuple[float, float], AircraftCandidate]]:
        """Build a well-conditioned, strictly feasible 2D simplex inside the box."""
        e_lo, e_hi = self.elevon_bounds
        d_lo, d_hi = self.dihedral_bounds
        e0 = _clamp(e_center, e_lo, e_hi)
        d0 = _clamp(d_center, d_lo, d_hi)

        step_e = scale * (e_hi - e_lo)
        step_d = scale * (d_hi - d_lo)
        if e0 + step_e > e_hi:
            step_e = -step_e
        if d0 + step_d > d_hi:
            step_d = -step_d

        p0 = (e0, d0)
        p1 = (_clamp(e0 + step_e, e_lo, e_hi), d0)
        p2 = (e0, _clamp(d0 + step_d, d_lo, d_hi))

        return self._evaluate_points_batch([p0, p1, p2], base_candidate)

    def optimize_trim(self, candidate: AircraftCandidate) -> TrimResult:
        """Optimize candidate's elevon and dihedral angles via bounded Nelder-Mead."""
        e0 = _clamp(
            0.5 * (candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg),
            self.elevon_bounds[0],
            self.elevon_bounds[1],
        )
        d0 = _clamp(
            candidate.config.wing.dihedral_deg,
            self.dihedral_bounds[0],
            self.dihedral_bounds[1],
        )
        # Direction 3: Physics-inverse Cm(alpha_trim)=0 analytical trim seed
        e_analytical = e0
        if candidate.geometry is not None and candidate.metadata.get("tier0_valid", False):
            try:
                polar = self.benchmark.build_polar(candidate, speed_mps=8.0)
                if polar.valid:
                    e_analytical = estimate_analytical_trim_elevon_deg(
                        polar=polar,
                        mass_kg=candidate.geometry.mass_kg,
                        current_elevon_deg=e0,
                        speed_mps=8.0,
                        elevon_bounds=self.elevon_bounds,
                    )
            except Exception:
                e_analytical = e0

        # Batched Coarse-to-Fine 2D probe: evaluates initial point + physics-guided 2D grid in ONE batch
        e_lo, e_hi = self.elevon_bounds
        d_lo, d_hi = self.dihedral_bounds
        probe_e_vals = [
            e0,
            _clamp(e_analytical, e_lo, e_hi),
            _clamp(e_analytical + 1.8, e_lo, e_hi),
            _clamp(e_analytical - 1.5, e_lo, e_hi),
        ]
        probe_d_vals = [
            d0,
            _clamp(max(3.5, d0), d_lo, d_hi),
            _clamp(min(d_hi, max(5.5, d0 + 2.0)), d_lo, d_hi),
        ]
        coarse_pts: List[Tuple[float, float]] = [(e0, d0)]
        seen_pts = {(round(e0, 3), round(d0, 3))}
        for pe in probe_e_vals:
            for pd in probe_d_vals:
                key = (round(pe, 3), round(pd, 3))
                if key not in seen_pts:
                    seen_pts.add(key)
                    coarse_pts.append((pe, pd))
                if len(coarse_pts) >= 9:
                    break
            if len(coarse_pts) >= 9:
                break

        coarse_eval = self._evaluate_points_batch(coarse_pts, candidate)
        initial_score = max(0.0, -(coarse_eval[0][0]))
        coarse_eval.sort(key=lambda item: item[0])

        # Second batched fine probe around the best coarse point
        best_e, best_d = coarse_eval[0][1]
        fine_pts: List[Tuple[float, float]] = []
        for de, dd in [(-0.7, 0.0), (0.7, 0.0), (0.0, -1.0), (0.0, 1.0), (0.5, 0.7)]:
            pe = _clamp(best_e + de, e_lo, e_hi)
            pd = _clamp(best_d + dd, d_lo, d_hi)
            key = (round(pe, 3), round(pd, 3))
            if key not in seen_pts:
                seen_pts.add(key)
                fine_pts.append((pe, pd))
        all_eval = list(coarse_eval)
        if fine_pts:
            all_eval.extend(self._evaluate_points_batch(fine_pts, candidate))
        all_eval.sort(key=lambda item: item[0])

        # Build well-conditioned initial simplex from best distinct probed points
        simplex = [all_eval[0]]
        for item in all_eval[1:]:
            if len(simplex) == 3:
                break
            if all(math.hypot(item[1][0] - s[1][0], item[1][1] - s[1][1]) > 0.15 for s in simplex):
                simplex.append(item)
        while len(simplex) < 3:
            simplex = self._build_simplex(best_e, best_d, scale=0.08, base_candidate=candidate)
            break

        alpha = 1.0
        gamma = 2.0
        rho = 0.5
        sigma = 0.5

        iterations = 0
        converged = False
        restarts_used = 0

        e_mid = 0.5 * (self.elevon_bounds[0] + self.elevon_bounds[1])
        d_mid = 0.5 * (self.dihedral_bounds[0] + self.dihedral_bounds[1])
        restart_anchors = [
            (e_analytical, d0),
            (e_mid, d_mid),
            (
                _clamp(1.5, self.elevon_bounds[0], self.elevon_bounds[1]),
                _clamp(3.0, self.dihedral_bounds[0], self.dihedral_bounds[1]),
            ),
        ]

        global_best = min(simplex, key=lambda item: item[0])

        polish_iters = min(self.max_iter, 4)
        for _ in range(polish_iters):
            iterations += 1
            simplex.sort(key=lambda item: item[0])
            best_cost, best_v, best_cand = simplex[0]
            worst_cost, worst_v, _ = simplex[-1]
            second_worst_cost, _, _ = simplex[-2]

            if best_cost < global_best[0]:
                global_best = simplex[0]

            diameter, area = self._simplex_geometry(simplex)
            cost_spread = abs(worst_cost - best_cost)
            in_stall_plateau = best_cost >= -1.0e-6
            is_degenerate = area < 1.0e-5

            if not in_stall_plateau and cost_spread < self.cost_tol and diameter < self.param_tol:
                converged = True
                break

            if (in_stall_plateau or is_degenerate) and restarts_used < self.max_restarts:
                anchor = restart_anchors[restarts_used % len(restart_anchors)]
                restarts_used += 1
                simplex = self._build_simplex(
                    anchor[0], anchor[1], scale=0.18, base_candidate=candidate
                )
                continue

            c_e = 0.5 * (simplex[0][1][0] + simplex[1][1][0])
            c_d = 0.5 * (simplex[0][1][1] + simplex[1][1][1])

            r_e_raw = c_e + alpha * (c_e - worst_v[0])
            r_d_raw = c_d + alpha * (c_d - worst_v[1])
            cost_r, v_r, cand_r = self._evaluate_point(r_e_raw, r_d_raw, candidate)

            if best_cost <= cost_r < second_worst_cost:
                simplex[-1] = (cost_r, v_r, cand_r)
                continue

            if cost_r < best_cost:
                e_e_raw = c_e + gamma * (v_r[0] - c_e)
                e_d_raw = c_d + gamma * (v_r[1] - c_d)
                cost_e, v_e, cand_e = self._evaluate_point(e_e_raw, e_d_raw, candidate)
                if cost_e < cost_r:
                    simplex[-1] = (cost_e, v_e, cand_e)
                else:
                    simplex[-1] = (cost_r, v_r, cand_r)
                continue

            if cost_r < worst_cost:
                con_e_raw = c_e + rho * (v_r[0] - c_e)
                con_d_raw = c_d + rho * (v_r[1] - c_d)
            else:
                con_e_raw = c_e + rho * (worst_v[0] - c_e)
                con_d_raw = c_d + rho * (worst_v[1] - c_d)

            cost_con, v_con, cand_con = self._evaluate_point(con_e_raw, con_d_raw, candidate)
            if cost_con < worst_cost:
                simplex[-1] = (cost_con, v_con, cand_con)
                continue

            v1_raw = (
                best_v[0] + sigma * (simplex[1][1][0] - best_v[0]),
                best_v[1] + sigma * (simplex[1][1][1] - best_v[1]),
            )
            v2_raw = (
                best_v[0] + sigma * (simplex[2][1][0] - best_v[0]),
                best_v[1] + sigma * (simplex[2][1][1] - best_v[1]),
            )
            shrunk = self._evaluate_points_batch([v1_raw, v2_raw], candidate)
            simplex[1] = shrunk[0]
            simplex[2] = shrunk[1]

        simplex.sort(key=lambda item: item[0])
        if simplex[0][0] < global_best[0]:
            global_best = simplex[0]

        _, final_v, final_cand = global_best
        final_ok, final_reasons = validate_tier0(final_cand)
        final_tier0_valid = final_ok and final_cand.geometry is not None and (final_cand.metadata.get("tier0_valid") is not False)
        final_score = (
            float(final_cand.benchmark.composite_score)
            if (final_tier0_valid and final_cand.benchmark and final_cand.benchmark.valid)
            else 0.0
        )
        clamped_best_elevon = _clamp(final_v[0], self.elevon_bounds[0], self.elevon_bounds[1])
        clamped_best_dihedral = _clamp(final_v[1], self.dihedral_bounds[0], self.dihedral_bounds[1])

        if final_tier0_valid and final_score > initial_score:
            candidate.config = final_cand.config
            candidate.geometry = final_cand.geometry
            candidate.benchmark = final_cand.benchmark
            if "vlm_polar" in final_cand.metadata:
                candidate.metadata["vlm_polar"] = dict(final_cand.metadata["vlm_polar"])
            if final_cand.descriptor is not None:
                candidate.descriptor = final_cand.descriptor
            elif candidate.geometry and candidate.benchmark:
                try:
                    stability = min(
                        float(candidate.benchmark.low_speed.stability),
                        float(candidate.benchmark.mid_speed.stability),
                    )
                    candidate.descriptor = candidate.geometry.compute_behavior_descriptor(stability=stability, use_planform=True)
                except Exception:
                    candidate.descriptor = None
            candidate.step_count = final_cand.step_count
            candidate.metadata["tier0_valid"] = True
            candidate.metadata["tier0_reasons"] = list(final_reasons)
            if getattr(final_cand, "raw_genome", None) is not None:
                candidate.raw_genome = final_cand.raw_genome
            # Sync or clear cached 3D mesh and VLM polar so Stage 4 evaluates trimmed geometry
            for cache_attr in ("_folded_cache", "_vlm_polar_cache"):
                if hasattr(final_cand, cache_attr):
                    setattr(candidate, cache_attr, getattr(final_cand, cache_attr))
                elif hasattr(candidate, cache_attr):
                    delattr(candidate, cache_attr)

        return TrimResult(
            candidate_id=candidate.candidate_id,
            optimal_elevon_deg=clamped_best_elevon,
            optimal_dihedral_deg=clamped_best_dihedral,
            initial_score=initial_score,
            optimized_score=final_score,
            iterations=iterations,
            converged=converged,
        )
