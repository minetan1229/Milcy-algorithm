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
    if not math.isfinite(v):
        return 0.5 * (low + high)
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
    for name, val in (
        ("mass_kg", mass_kg),
        ("speed_mps", speed_mps),
        ("rho", rho),
        ("gravity", gravity),
    ):
        if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"{name} must be positive and finite, got {val!r}")
    if isinstance(current_elevon_deg, bool) or not math.isfinite(float(current_elevon_deg)):
        raise ValueError(f"current_elevon_deg must be finite, got {current_elevon_deg!r}")
    e_lo, e_hi = float(elevon_bounds[0]), float(elevon_bounds[1])
    if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo <= e_hi):
        raise ValueError(f"Invalid elevon_bounds: {elevon_bounds!r}")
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
        self.max_iter = max(0, int(max_iter))
        e_lo, e_hi = float(elevon_bounds[0]), float(elevon_bounds[1])
        d_lo, d_hi = float(dihedral_bounds[0]), float(dihedral_bounds[1])
        if not (math.isfinite(e_lo) and math.isfinite(e_hi) and e_lo <= e_hi):
            raise ValueError(f"Invalid elevon_bounds: {elevon_bounds!r} (must be finite with lo <= hi)")
        if not (math.isfinite(d_lo) and math.isfinite(d_hi) and d_lo <= d_hi):
            raise ValueError(f"Invalid dihedral_bounds: {dihedral_bounds!r} (must be finite with lo <= hi)")
        self.elevon_bounds = (e_lo, e_hi)
        self.dihedral_bounds = (d_lo, d_hi)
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

    def _project_for_candidate(
        self,
        elevon: float,
        dihedral: float,
        base_candidate: AircraftCandidate,
    ) -> Tuple[float, float, float]:
        clamped_e, clamped_d, barrier_penalty = self._project(elevon, dihedral)
        if bool(getattr(self.adapter, "strict_v2", False)):
            if base_candidate.config.wing.has_winglet:
                clamped_e = 0.0
            elif 0.0 < abs(clamped_e) < 2.0:
                clamped_e = 0.0 if abs(clamped_e) < 1.0 else _clamp(
                    math.copysign(2.0, clamped_e), self.elevon_bounds[0], self.elevon_bounds[1]
                )
        return clamped_e, clamped_d, barrier_penalty

    def _evaluate_point(
        self,
        elevon: float,
        dihedral: float,
        base_candidate: AircraftCandidate,
    ) -> Tuple[float, Tuple[float, float], AircraftCandidate]:
        """Evaluate projected (elevon, dihedral) and return (cost, feasible_pt, candidate)."""
        clamped_e, clamped_d, barrier_penalty = self._project_for_candidate(elevon, dihedral, base_candidate)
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
        # Returned coordinates are already projected onto the feasible box, so store pure
        # feasible cost (-score) to avoid penalizing boundary optima relative to worse interior points.
        cost = -score
        return cost, (clamped_e, clamped_d), cand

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

        elevon_fixed = bool(getattr(self.adapter, "strict_v2", False)) and base_candidate.config.wing.has_winglet
        if elevon_fixed:
            p0 = (0.0, d0)
            p1 = (0.0, _clamp(d0 + step_d, d_lo, d_hi))
            p2 = (0.0, _clamp(d0 - 0.5 * step_d, d_lo, d_hi))
        else:
            p0 = (e0, d0)
            p1 = (_clamp(e0 + step_e, e_lo, e_hi), d0)
            p2 = (e0, _clamp(d0 + step_d, d_lo, d_hi))

        if (e_hi - e_lo) <= 1.0e-12 and (d_hi - d_lo) <= 1.0e-12:
            item = self._evaluate_point(e0, d0, base_candidate)
            return [item, item, item]
        pts = [p0, p1, p2]
        if hasattr(self.benchmark, "evaluate_batch"):
            compiled: List[Tuple[float, Tuple[float, float], AircraftCandidate, bool]] = []
            valid_cands: List[AircraftCandidate] = []
            for e_val, d_val in pts:
                ce, cd_val, bpen = self._project_for_candidate(e_val, d_val, base_candidate)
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
                )
                cand = self.adapter.compile_candidate(new_cfg, candidate_id=f"{base_candidate.candidate_id}-trim")
                ok, reasons = validate_tier0(cand)
                is_ok = ok and cand.geometry is not None and cand.metadata.get("tier0_valid") is not False
                if not is_ok:
                    cand.metadata["tier0_valid"] = False
                    cand.metadata["tier0_reasons"] = list(reasons)
                else:
                    valid_cands.append(cand)
                compiled.append((bpen, (ce, cd_val), cand, is_ok))
            if valid_cands:
                if self.high_fidelity and hasattr(self.benchmark, "evaluate_high_fidelity"):
                    for vc in valid_cands:
                        vc.benchmark = self.benchmark.evaluate_high_fidelity(
                            vc, n_span=self.n_span, n_chord=self.n_chord
                        )
                else:
                    self.benchmark.evaluate_batch(valid_cands)
            simplex_out: List[Tuple[float, Tuple[float, float], AircraftCandidate]] = []
            for bpen, pt_v, cand, is_ok in compiled:
                if not is_ok:
                    simplex_out.append((1.0 + bpen, pt_v, cand))
                else:
                    bench = cand.benchmark
                    sc = bench.composite_score if (bench and bench.valid and math.isfinite(bench.composite_score)) else 0.0
                    simplex_out.append((-sc, pt_v, cand))
            return simplex_out
        c0, v0, cand0 = self._evaluate_point(p0[0], p0[1], base_candidate)
        c1, v1, cand1 = self._evaluate_point(p1[0], p1[1], base_candidate)
        c2, v2, cand2 = self._evaluate_point(p2[0], p2[1], base_candidate)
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
        simplex = self._build_simplex(e0, d0, scale=0.12, base_candidate=candidate)
        p0_cand = simplex[0][2]
        orig_matches_p0 = (
            abs(candidate.config.wing.elevon_left_deg - e0) <= 1.0e-9
            and abs(candidate.config.wing.elevon_right_deg - e0) <= 1.0e-9
            and abs(candidate.config.wing.dihedral_deg - d0) <= 1.0e-9
        )
        # Only compare against orig_score when incoming benchmark matches current lattice fidelity
        # so Stage 2 (10x5) -> Stage 2.5 (12x6) improvements are never silently discarded.
        same_fidelity = True
        if self.high_fidelity:
            prev_lat = str(candidate.metadata.get("vlm_polar", {}).get("high_fidelity_lattice", ""))
            same_fidelity = prev_lat == f"{self.n_span}x{self.n_chord}"
        p0_ok, p0_reasons = validate_tier0(p0_cand)
        p0_valid = (
            p0_ok and p0_cand.geometry is not None and p0_cand.metadata.get("tier0_valid") is not False
            and p0_cand.benchmark is not None and p0_cand.benchmark.valid
            and math.isfinite(p0_cand.benchmark.composite_score)
        )
        simplex_best_score = float(p0_cand.benchmark.composite_score) if (p0_valid and p0_cand.benchmark is not None) else 0.0
        if same_fidelity:
            initial_score = max(orig_score, simplex_best_score) if orig_matches_p0 else orig_score
        elif orig_matches_p0:
            initial_score = simplex_best_score
        else:
            orig_ok, orig_reasons = validate_tier0(candidate)
            if orig_ok and candidate.geometry is not None and candidate.metadata.get("tier0_valid") is not False and hasattr(self.benchmark, "evaluate_high_fidelity"):
                orig_hf = self.benchmark.evaluate_high_fidelity(candidate, n_span=self.n_span, n_chord=self.n_chord)
                candidate.benchmark = orig_hf
                initial_score = float(orig_hf.composite_score) if (orig_hf.valid and math.isfinite(orig_hf.composite_score)) else 0.0
                if not (orig_hf.valid and math.isfinite(orig_hf.composite_score)) and isinstance(candidate.metadata.get("vlm_polar"), dict):
                    candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            else:
                candidate.metadata["tier0_valid"] = False
                candidate.metadata["tier0_reasons"] = list(orig_reasons)
                if isinstance(candidate.metadata.get("vlm_polar"), dict):
                    candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
                initial_score = 0.0

        zero_width = (self.elevon_bounds[1] - self.elevon_bounds[0]) <= 1.0e-12 and (self.dihedral_bounds[1] - self.dihedral_bounds[0]) <= 1.0e-12
        # Direction 3: Physics-inverse Cm(alpha_trim)=0 analytical trim seed (with CL_delta_e coupling)
        e_analytical = e0
        if self.max_iter > 0 and not zero_width and candidate.geometry is not None and candidate.metadata.get("tier0_valid", False):
            try:
                polar = (
                    self.benchmark.build_polar(candidate, speed_mps=8.0, n_span=self.n_span, n_chord=self.n_chord)
                    if self.high_fidelity
                    else self.benchmark.build_polar(candidate, speed_mps=8.0)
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
            except Exception:
                e_analytical = e0

        if abs(e_analytical - e0) > 0.25:
            c_ana, v_ana, cand_ana = self._evaluate_point(e_analytical, d0, candidate)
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
        converged = zero_width
        restarts_used = 0

        e_mid = 0.5 * (self.elevon_bounds[0] + self.elevon_bounds[1])
        d_mid = 0.5 * (self.dihedral_bounds[0] + self.dihedral_bounds[1])
        _strict_v2 = bool(getattr(self.adapter, "strict_v2", False))
        _anchor_e = 0.0 if (_strict_v2 and candidate.config.wing.has_winglet) else _clamp(
            2.5 if _strict_v2 else 1.5, self.elevon_bounds[0], self.elevon_bounds[1]
        )
        restart_anchors = [
            (0.0 if (_strict_v2 and candidate.config.wing.has_winglet) else e_analytical, d0),
            (0.0 if (_strict_v2 and candidate.config.wing.has_winglet) else e_mid, d_mid),
            (
                _anchor_e,
                _clamp(3.0, self.dihedral_bounds[0], self.dihedral_bounds[1]),
            ),
        ]

        global_best = min(simplex, key=lambda item: item[0])

        for _ in range(0 if zero_width else self.max_iter):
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
            elevon_fixed = bool(getattr(self.adapter, "strict_v2", False)) and candidate.config.wing.has_winglet
            is_degenerate = (diameter < 1.0e-4) if elevon_fixed else (area < 1.0e-5)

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
                # Outside contraction (Lagarias et al. 1998): accept iff cost_con <= cost_r
                con_e_raw = c_e + rho * (v_r[0] - c_e)
                con_d_raw = c_d + rho * (v_r[1] - c_d)
                cost_con, v_con, cand_con = self._evaluate_point(con_e_raw, con_d_raw, candidate)
                if cost_con <= cost_r:
                    simplex[-1] = (cost_con, v_con, cand_con)
                    continue
            else:
                # Inside contraction: accept iff cost_con < worst_cost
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
            cost1_new, v1_new, cand1_new = self._evaluate_point(v1_raw[0], v1_raw[1], candidate)
            cost2_new, v2_new, cand2_new = self._evaluate_point(v2_raw[0], v2_raw[1], candidate)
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

        applied = final_tier0_valid and final_score > initial_score
        sync_cand = final_cand if applied else (p0_cand if ((not same_fidelity or candidate.benchmark is None) and orig_matches_p0 and p0_valid) else None)
        sync_reasons = final_reasons if applied else p0_reasons
        if sync_cand is not None:
            candidate.config = sync_cand.config
            candidate.geometry = sync_cand.geometry
            candidate.benchmark = sync_cand.benchmark
            if "vlm_polar" in sync_cand.metadata:
                candidate.metadata["vlm_polar"] = dict(sync_cand.metadata["vlm_polar"])
            if "macro_steps" in sync_cand.metadata:
                candidate.metadata["macro_steps"] = list(sync_cand.metadata["macro_steps"])
            if sync_cand.descriptor is not None:
                candidate.descriptor = sync_cand.descriptor
            candidate.step_count = sync_cand.step_count
            candidate.metadata["tier0_valid"] = True
            candidate.metadata["tier0_reasons"] = list(sync_reasons)
            if getattr(sync_cand, "raw_genome", None) is not None:
                candidate.raw_genome = sync_cand.raw_genome
            # Sync or clear cached 3D mesh and VLM polar so Stage 4 evaluates trimmed geometry
            for cache_attr in ("_folded_cache", "_vlm_polar_cache"):
                if hasattr(sync_cand, cache_attr):
                    setattr(candidate, cache_attr, getattr(sync_cand, cache_attr))
                elif hasattr(candidate, cache_attr):
                    delattr(candidate, cache_attr)

        if not applied:
            reported_elevon = 0.5 * (
                candidate.config.wing.elevon_left_deg + candidate.config.wing.elevon_right_deg
            )
            reported_dihedral = float(candidate.config.wing.dihedral_deg)
            if not same_fidelity and orig_matches_p0 and not p0_valid:
                candidate.benchmark = p0_cand.benchmark
                if isinstance(candidate.metadata.get("vlm_polar"), dict):
                    candidate.metadata["vlm_polar"].pop("high_fidelity_lattice", None)
            reported_score = initial_score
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
