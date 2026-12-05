"""Stage 3: Bounded Nelder-Mead local continuous parameter optimization."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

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
    cm_delta_e_per_deg: float = 0.0080,
    cl_delta_e_per_deg: float = -0.0180,
    rho: float = 1.225,
    gravity: float = 9.80665,
) -> float:
    """Analytically invert Cm(alpha_trim) = 0 at steady-glide CL with CL_delta_e coupling."""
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
    # Coupled control effectiveness accounting for CL_delta_e shift of alpha_trim
    eff_cm_de = cm_delta_e_per_deg - (cm_alpha / cl_alpha) * cl_delta_e_per_deg
    if eff_cm_de < 1.0e-4:
        eff_cm_de = max(cm_delta_e_per_deg, 1.0e-4)
    delta_e = -cm_at_trim / eff_cm_de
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
        high_fidelity: bool = False,
        n_span: int = 12,
        n_chord: int = 6,
    ) -> None:
        self.adapter = adapter or OrigamiAdapter()
        self.benchmark = benchmark or DeterministicFlightBenchmark()
        self.max_iter = max(1, int(max_iter))
        self.elevon_bounds = elevon_bounds
        self.dihedral_bounds = dihedral_bounds
        self.max_restarts = max(0, int(max_restarts))
        self.cost_tol = float(cost_tol)
        self.param_tol = float(param_tol)
        self.high_fidelity = bool(high_fidelity)
        self.n_span = int(n_span)
        self.n_chord = int(n_chord)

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
        eval_cache: Optional[Dict[Tuple[float, float], Tuple[float, AircraftCandidate]]] = None,
    ) -> Tuple[float, Tuple[float, float], AircraftCandidate]:
        """Evaluate projected (elevon, dihedral) and return (cost, feasible_pt, candidate)."""
        clamped_e, clamped_d, barrier_penalty = self._project(elevon, dihedral)
        cache_key = (round(clamped_e, 9), round(clamped_d, 9))
        if eval_cache is not None and cache_key in eval_cache:
            base_cost, cached_cand = eval_cache[cache_key]
            return base_cost + barrier_penalty, (clamped_e, clamped_d), cached_cand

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
            grain_angle_deg=base_candidate.config.grain_angle_deg,
            paper_mode=base_candidate.config.paper_mode,
        )
        cand = self.adapter.compile_candidate(
            new_cfg,
            candidate_id=f"{base_candidate.candidate_id}-trim",
        )
        tier0_ok, tier0_reasons = validate_tier0(cand)
        if not tier0_ok or cand.geometry is None or cand.metadata.get("tier0_valid") is False:
            cand.metadata["tier0_valid"] = False
            cand.metadata["tier0_reasons"] = list(tier0_reasons)
            if eval_cache is not None:
                eval_cache[cache_key] = (1.0, cand)
            return (1.0 + barrier_penalty, (clamped_e, clamped_d), cand)
        if self.high_fidelity and hasattr(self.benchmark, "evaluate_high_fidelity"):
            bench = self.benchmark.evaluate_high_fidelity(cand, n_span=self.n_span, n_chord=self.n_chord)
        else:
            bench = self.benchmark.evaluate_candidate(cand)
        cand.benchmark = bench
        score = (
            bench.composite_score
            if (bench.valid and math.isfinite(bench.composite_score))
            else 0.0
        )
        base_cost = -score
        if eval_cache is not None:
            eval_cache[cache_key] = (base_cost, cand)
        # Keep barrier_penalty (0.0 strictly inside/on box, > 0.0 only for out-of-bounds reflections)
        cost = base_cost + barrier_penalty
        return cost, (clamped_e, clamped_d), cand

    def _build_simplex(
        self,
        e_center: float,
        d_center: float,
        scale: float,
        base_candidate: AircraftCandidate,
        eval_cache: Optional[Dict[Tuple[float, float], Tuple[float, AircraftCandidate]]] = None,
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

        pts = [p0, p1, p2]
        if hasattr(self.benchmark, "evaluate_batch"):
            compiled: List[
                Tuple[
                    float,
                    Tuple[float, float],
                    Tuple[float, float],
                    Optional[float],
                    AircraftCandidate,
                    bool,
                ]
            ] = []
            valid_cands: List[AircraftCandidate] = []
            pending_keys: Dict[Tuple[float, float], Tuple[AircraftCandidate, bool]] = {}
            for e_val, d_val in pts:
                ce, cd_val, bpen = self._project(e_val, d_val)
                cache_key = (round(ce, 9), round(cd_val, 9))
                if eval_cache is not None and cache_key in eval_cache:
                    cached_base_cost, cached_cand = eval_cache[cache_key]
                    compiled.append((bpen, (ce, cd_val), cache_key, cached_base_cost, cached_cand, True))
                    continue
                if cache_key in pending_keys:
                    pend_cand, pend_ok = pending_keys[cache_key]
                    compiled.append((bpen, (ce, cd_val), cache_key, None, pend_cand, pend_ok))
                    continue
                new_wing = ParametricWingSpec(
                    wingspan_ratio=base_candidate.config.wing.wingspan_ratio,
                    dihedral_deg=cd_val,
                    elevon_left_deg=ce,
                    elevon_right_deg=ce,
                    winglet_angle_deg=base_candidate.config.wing.winglet_angle_deg,
                    has_winglet=base_candidate.config.wing.has_winglet,
                )
                new_cfg = ParametricOrigamiConfig(
                    nose=base_candidate.config.nose,
                    keel=base_candidate.config.keel,
                    wing=new_wing,
                    paper_gsm=base_candidate.config.paper_gsm,
                    grain_angle_deg=base_candidate.config.grain_angle_deg,
                    paper_mode=base_candidate.config.paper_mode,
                )
                cand = self.adapter.compile_candidate(new_cfg, candidate_id=f"{base_candidate.candidate_id}-trim")
                ok, reasons = validate_tier0(cand)
                is_ok = ok and cand.geometry is not None and cand.metadata.get("tier0_valid") is not False
                if not is_ok:
                    cand.metadata["tier0_valid"] = False
                    cand.metadata["tier0_reasons"] = list(reasons)
                else:
                    valid_cands.append(cand)
                pending_keys[cache_key] = (cand, is_ok)
                compiled.append((bpen, (ce, cd_val), cache_key, None, cand, is_ok))
            if valid_cands:
                if self.high_fidelity and hasattr(self.benchmark, "evaluate_high_fidelity"):
                    for vc in valid_cands:
                        vc.benchmark = self.benchmark.evaluate_high_fidelity(
                            vc, n_span=self.n_span, n_chord=self.n_chord
                        )
                else:
                    self.benchmark.evaluate_batch(valid_cands)
            simplex_out: List[Tuple[float, Tuple[float, float], AircraftCandidate]] = []
            for bpen, pt_v, cache_key, opt_base_cost, cand, is_ok in compiled:
                if opt_base_cost is not None:
                    simplex_out.append((opt_base_cost + bpen, pt_v, cand))
                    continue
                if not is_ok:
                    base_cost = 1.0
                else:
                    bench = cand.benchmark
                    sc = bench.composite_score if (bench and bench.valid and math.isfinite(bench.composite_score)) else 0.0
                    base_cost = -sc
                if eval_cache is not None:
                    eval_cache[cache_key] = (base_cost, cand)
                simplex_out.append((base_cost + bpen, pt_v, cand))
            return simplex_out
        c0, v0, cand0 = self._evaluate_point(p0[0], p0[1], base_candidate, eval_cache=eval_cache)
        c1, v1, cand1 = self._evaluate_point(p1[0], p1[1], base_candidate, eval_cache=eval_cache)
        c2, v2, cand2 = self._evaluate_point(p2[0], p2[1], base_candidate, eval_cache=eval_cache)
        return [(c0, v0, cand0), (c1, v1, cand1), (c2, v2, cand2)]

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
        orig_score = (
            float(candidate.benchmark.composite_score)
            if (
                candidate.benchmark is not None
                and candidate.benchmark.valid
                and math.isfinite(candidate.benchmark.composite_score)
            )
            else 0.0
        )
        eval_cache: Dict[Tuple[float, float], Tuple[float, AircraftCandidate]] = {}
        simplex = self._build_simplex(e0, d0, scale=0.12, base_candidate=candidate, eval_cache=eval_cache)
        # Only compare against orig_score when incoming benchmark matches current lattice fidelity
        # so Stage 2 (10x5) -> Stage 2.5 (12x6) improvements are never silently discarded.
        same_fidelity = True
        if self.high_fidelity:
            prev_lat = str(candidate.metadata.get("vlm_polar", {}).get("high_fidelity_lattice", ""))
            same_fidelity = prev_lat == f"{self.n_span}x{self.n_chord}"
        simplex_best_score = max(0.0, -(simplex[0][0]))
        initial_score = max(orig_score, simplex_best_score) if same_fidelity else simplex_best_score

        # Direction 3: Physics-inverse Cm(alpha_trim)=0 analytical trim seed (with CL_delta_e coupling)
        e_analytical = e0
        if candidate.geometry is not None and candidate.metadata.get("tier0_valid", False):
            try:
                # Reuse simplex[0][2]'s already-cached VLM polar at (e0, d0) when config matches
                polar_cand = candidate
                if (
                    simplex
                    and simplex[0][2].geometry is not None
                    and simplex[0][2].metadata.get("tier0_valid", False)
                    and abs(float(candidate.config.wing.elevon_left_deg) - e0) <= 1.0e-12
                    and abs(float(candidate.config.wing.elevon_right_deg) - e0) <= 1.0e-12
                    and abs(float(candidate.config.wing.dihedral_deg) - d0) <= 1.0e-12
                ):
                    polar_cand = simplex[0][2]
                polar = (
                    self.benchmark.build_polar(polar_cand, speed_mps=8.0, n_span=self.n_span, n_chord=self.n_chord)
                    if self.high_fidelity
                    else self.benchmark.build_polar(polar_cand, speed_mps=8.0)
                )
                if polar.valid:
                    # Estimate airframe-specific dCm0/d(elevon_deg) and dCL0/d(elevon_deg) from initial simplex
                    cm_de = 0.0080
                    cl_de = -0.0180
                    if len(simplex) >= 2:
                        e_a, e_b = simplex[0][1][0], simplex[1][1][0]
                        p_a = simplex[0][2].metadata.get("vlm_polar", {})
                        p_b = simplex[1][2].metadata.get("vlm_polar", {})
                        if abs(e_b - e_a) > 0.1 and "cm0" in p_a and "cm0" in p_b:
                            slope_est = (float(p_b["cm0"]) - float(p_a["cm0"])) / (e_b - e_a)
                            if math.isfinite(slope_est) and slope_est > 1.0e-3:
                                cm_de = _clamp(slope_est, 0.002, 0.025)
                        if abs(e_b - e_a) > 0.1 and "cl0" in p_a and "cl0" in p_b:
                            cl_est = (float(p_b["cl0"]) - float(p_a["cl0"])) / (e_b - e_a)
                            if math.isfinite(cl_est) and cl_est < -1.0e-3:
                                cl_de = _clamp(cl_est, -0.060, -0.002)
                    e_analytical = estimate_analytical_trim_elevon_deg(
                        polar=polar,
                        mass_kg=candidate.geometry.mass_kg,
                        current_elevon_deg=e0,
                        speed_mps=8.0,
                        elevon_bounds=self.elevon_bounds,
                        cm_delta_e_per_deg=cm_de,
                        cl_delta_e_per_deg=cl_de,
                    )
            except (ValueError, ZeroDivisionError, OverflowError):
                e_analytical = e0

        if abs(e_analytical - e0) > 0.25:
            c_ana, v_ana, cand_ana = self._evaluate_point(e_analytical, d0, candidate, eval_cache=eval_cache)
            # Replace a d==d0 vertex so the 2D simplex never collapses collinearly
            same_d_indices = [idx for idx, item in enumerate(simplex) if abs(item[1][1] - d0) < 1.0e-6]
            target_idx = max(same_d_indices, key=lambda idx: simplex[idx][0]) if same_d_indices else len(simplex) - 1
            if c_ana < simplex[target_idx][0]:
                trial = list(simplex)
                trial[target_idx] = (c_ana, v_ana, cand_ana)
                _, trial_area = self._simplex_geometry(trial)
                if trial_area >= 1.0e-5:
                    simplex = trial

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

        for _ in range(self.max_iter):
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
                    anchor[0], anchor[1], scale=0.18, base_candidate=candidate, eval_cache=eval_cache
                )
                continue

            c_e = 0.5 * (simplex[0][1][0] + simplex[1][1][0])
            c_d = 0.5 * (simplex[0][1][1] + simplex[1][1][1])

            r_e_raw = c_e + alpha * (c_e - worst_v[0])
            r_d_raw = c_d + alpha * (c_d - worst_v[1])
            cost_r, v_r, cand_r = self._evaluate_point(r_e_raw, r_d_raw, candidate, eval_cache=eval_cache)

            if best_cost <= cost_r < second_worst_cost:
                simplex[-1] = (cost_r, v_r, cand_r)
                continue

            if cost_r < best_cost:
                e_e_raw = c_e + gamma * (v_r[0] - c_e)
                e_d_raw = c_d + gamma * (v_r[1] - c_d)
                cost_e, v_e, cand_e = self._evaluate_point(e_e_raw, e_d_raw, candidate, eval_cache=eval_cache)
                if cost_e < cost_r:
                    simplex[-1] = (cost_e, v_e, cand_e)
                else:
                    simplex[-1] = (cost_r, v_r, cand_r)
                continue

            if cost_r < worst_cost:
                # Outside contraction (Lagarias et al. 1998): accept iff cost_con <= cost_r
                con_e_raw = c_e + rho * (v_r[0] - c_e)
                con_d_raw = c_d + rho * (v_r[1] - c_d)
                cost_con, v_con, cand_con = self._evaluate_point(con_e_raw, con_d_raw, candidate, eval_cache=eval_cache)
                if cost_con <= cost_r:
                    simplex[-1] = (cost_con, v_con, cand_con)
                    continue
            else:
                # Inside contraction: accept iff cost_con < worst_cost
                con_e_raw = c_e + rho * (worst_v[0] - c_e)
                con_d_raw = c_d + rho * (worst_v[1] - c_d)
                cost_con, v_con, cand_con = self._evaluate_point(con_e_raw, con_d_raw, candidate, eval_cache=eval_cache)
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
            cost1_new, v1_new, cand1_new = self._evaluate_point(v1_raw[0], v1_raw[1], candidate, eval_cache=eval_cache)
            cost2_new, v2_new, cand2_new = self._evaluate_point(v2_raw[0], v2_raw[1], candidate, eval_cache=eval_cache)
            simplex[1] = (cost1_new, v1_new, cand1_new)
            simplex[2] = (cost2_new, v2_new, cand2_new)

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

        applied = False
        if final_tier0_valid and final_score > initial_score:
            applied = True
            candidate.config = final_cand.config
            candidate.geometry = final_cand.geometry
            candidate.benchmark = final_cand.benchmark
            if "vlm_polar" in final_cand.metadata:
                candidate.metadata["vlm_polar"] = dict(final_cand.metadata["vlm_polar"])
            if "macro_steps" in final_cand.metadata:
                candidate.metadata["macro_steps"] = list(final_cand.metadata["macro_steps"])
            if final_cand.descriptor is not None:
                candidate.descriptor = final_cand.descriptor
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

        if not applied:
            reported_elevon = 0.5 * (
                candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg
            )
            reported_dihedral = float(candidate.config.wing.dihedral_deg)
            reported_score = orig_score
        else:
            reported_elevon = clamped_best_elevon
            reported_dihedral = clamped_best_dihedral
            reported_score = final_score

        return TrimResult(
            candidate_id=candidate.candidate_id,
            optimal_elevon_deg=reported_elevon,
            optimal_dihedral_deg=reported_dihedral,
            initial_score=initial_score,
            optimized_score=reported_score,
            iterations=iterations,
            converged=converged,
        )
