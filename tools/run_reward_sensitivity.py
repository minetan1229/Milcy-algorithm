#!/usr/bin/env python3
"""Systematic reward-shaping constant sensitivity analysis for Milcy-algorithm (ISS-706).

Perturbs key reward/penalty constants by +/-20% around their nominal values:
  - perturbation_weight   (0.25  -> 0.20 / 0.30)
  - stiffness_decay       (2.50  -> 2.00 / 3.00)
  - flight_time_exp       (1.00  -> 0.80 / 1.20)
  - ld_exp                (0.50  -> 0.40 / 0.60)
  - landing_penalty_slope (0.75  -> 0.60 / 0.90)

Computes Spearman's rho, Kendall's tau, Top-1 retention, Top-3 overlap, and
morphology descriptor stability across a realistic evaluated candidate pool,
writing a provenance-tagged JSON report to ``docs/data/reward_sensitivity_report.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import collect_provenance
from milcy.interfaces import AircraftCandidate, EvaluationMetric
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from tools.run_paper_benchmarks import _make_archive, _resolve_ssot_settings, reference_hand_designs


def spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman's rho with tie-averaging (returns 1.0 for identical rankings)."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 1.0

    def _ranks(vals: Sequence[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=float)
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j)
            i = j + 1
        return ranks

    rx = _ranks(xs) - np.mean(_ranks(xs))
    ry = _ranks(ys) - np.mean(_ranks(ys))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1.0e-12:
        return 1.0 if np.allclose(xs, ys) else 0.0
    return float(np.dot(rx, ry) / denom)


def kendall_tau_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Kendall's tau-b rank correlation coefficient."""
    from scipy.stats import kendalltau

    if len(xs) < 2 or len(xs) != len(ys):
        return 1.0
    res = kendalltau(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
    tau = float(res.statistic)
    if not math.isfinite(tau):
        return 1.0 if np.allclose(xs, ys) else 0.0
    return tau


def _metric_score_perturbed(
    m: EvaluationMetric,
    flight_time_exp: float = 1.0,
    ld_exp: float = 0.5,
    landing_penalty_slope: float = 0.75,
) -> float:
    """Evaluate EvaluationMetric score under perturbed reward exponents/slopes."""
    if m.crashed or m.diverged or m.status in ("crashed", "failed", "diverged", "error"):
        return 0.0
    if m.flight_time_s <= 0.0 or m.max_ld_ratio <= 0.0 or m.distance_m <= 0.0:
        return 0.0

    ld_clamped = max(0.0, min(m.max_ld_ratio, 40.0))
    h_energy = max(0.25, float(m.launch_altitude_m)) + (max(0.0, float(m.speed_mps)) ** 2) / (2.0 * 9.80665)
    eff_ld = max(0.0, min(ld_clamped, m.distance_m / h_energy, 25.0))
    glide_clamped = max(0.0, min(m.steady_glide_fraction, 1.0))
    stability_clamped = max(0.0, min(m.stability, 1.0))
    mean_speed = m.distance_m / max(0.1, m.flight_time_s)
    speed_factor = max(0.0, min(1.0, mean_speed / 2.0))
    bounce_penalty = 1.0 / (1.0 + 2.0 * max(0, int(m.bounce_count)))
    excess_roll = max(0.0, abs(float(m.max_abs_roll_deg)) - 45.0)
    attitude_penalty = math.exp(-excess_roll / 30.0)
    skim = max(0.0, min(1.0, float(m.ground_skim_fraction)))
    skim_penalty = math.exp(-3.0 * max(0.0, skim - 0.15))
    timeout_penalty = 0.85 if m.status == "timeout" else 1.0

    vy_land = float(m.landing_vy_mps)
    slope = max(0.0, min(0.95, float(landing_penalty_slope)))
    if vy_land >= -2.2:
        landing_softness = 1.0
    elif vy_land <= -4.0:
        landing_softness = 1.0 - slope
    else:
        landing_softness = 1.0 - slope * ((-2.2 - vy_land) / 1.8)

    return float(
        (m.flight_time_s ** float(flight_time_exp))
        * (eff_ld ** float(ld_exp))
        * glide_clamped
        * stability_clamped
        * speed_factor
        * bounce_penalty
        * attitude_penalty
        * skim_penalty
        * timeout_penalty
        * landing_softness
    )


def _score_candidate_under_params(
    cand: AircraftCandidate,
    *,
    perturbation_weight: float = 0.25,
    stiffness_decay: float = 2.5,
    flight_time_exp: float = 1.0,
    ld_exp: float = 0.5,
    landing_penalty_slope: float = 0.75,
) -> float:
    """Recompute composite score of an evaluated candidate under perturbed reward constants."""
    bm = cand.benchmark
    if bm is None or not bm.valid:
        return 0.0
    vlm_meta = cand.metadata.get("vlm_polar") or {}
    low_sc = _metric_score_perturbed(
        bm.low_speed,
        flight_time_exp=flight_time_exp,
        ld_exp=ld_exp,
        landing_penalty_slope=landing_penalty_slope,
    )
    mid_sc = _metric_score_perturbed(
        bm.mid_speed,
        flight_time_exp=flight_time_exp,
        ld_exp=ld_exp,
        landing_penalty_slope=landing_penalty_slope,
    )
    nominal_new = 0.5 * (low_sc + mid_sc)
    nominal_base = float(vlm_meta.get("nominal_score", nominal_new))
    worst_pert_base = float(vlm_meta.get("perturbation_worst_score", nominal_base))
    pert_ratio = (worst_pert_base / nominal_base) if nominal_base > 1.0e-9 else 1.0
    worst_pert_new = nominal_new * pert_ratio

    tip_ratio = float(vlm_meta.get("aeroelastic_tip_ratio", 0.0))
    stiff_base = float(vlm_meta.get("stiffness_factor", 1.0))
    base_tip_fac = math.exp(-2.5 * max(0.0, tip_ratio - 0.25))
    other_stiff_fac = (stiff_base / base_tip_fac) if base_tip_fac > 1.0e-9 else 1.0
    stiff_new = math.exp(-float(stiffness_decay) * max(0.0, tip_ratio - 0.25)) * other_stiff_fac
    stab_factor = float(vlm_meta.get("static_stability_factor", 1.0))

    w = float(perturbation_weight)
    return float(((1.0 - w) * nominal_new + w * worst_pert_new) * stiff_new * stab_factor)


def _top_k_descriptors(
    pool: Sequence[AircraftCandidate],
    scores: Sequence[float],
    k: int = 3,
) -> Dict[str, Any]:
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i].candidate_id))
    top_ids = [pool[i].candidate_id for i in order[:k]]
    top_cands = [pool[i] for i in order[:k]]
    ars = [float(c.descriptor.aspect_ratio) for c in top_cands if c.descriptor is not None]
    wls = [float(c.descriptor.wing_loading_kg_m2) for c in top_cands if c.descriptor is not None]
    sms = [float(c.descriptor.static_stability) for c in top_cands if c.descriptor is not None]
    return {
        "top1_id": top_ids[0] if top_ids else "",
        "top3_ids": top_ids,
        "top3_mean_aspect_ratio": float(np.mean(ars)) if ars else 0.0,
        "top3_mean_wing_loading_kg_m2": float(np.mean(wls)) if wls else 0.0,
        "top3_mean_static_stability": float(np.mean(sms)) if sms else 0.0,
    }


def run_reward_sensitivity(
    iterations: int = 24,
    bootstrap_count: int = 4,
    mcts_iterations: int = 12,
    seed: int = 42,
    duration_s: Optional[float] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run +/-20% reward constant sensitivity sweep on an evaluated candidate pool."""
    t_start = time.perf_counter()
    ssot = _resolve_ssot_settings(duration_s=duration_s)
    bench = DeterministicFlightBenchmark(
        duration_s=float(ssot["duration_s"]),
        dt=float(ssot["dt"]),
        device="cpu",
        perturbation_weight=float(ssot["perturbation_weight"]),
    )
    adapter = OrigamiAdapter()

    # Build candidate pool: 3 reference baselines + MAP-Elites search elites
    pool: List[AircraftCandidate] = []
    seen_ids: set[str] = set()
    for name, cfg in reference_hand_designs().items():
        c = adapter.compile_candidate(cfg, candidate_id=name)
        res = bench.evaluate_candidate(c)
        if res.valid:
            pool.append(c)
            seen_ids.add(c.candidate_id)

    archive = _make_archive(bins=ssot["bins"], ranges=ssot["ranges"])
    engine = MAPElitesEngine(
        archive=archive,
        adapter=adapter,
        benchmark=bench,
        seed=seed,
        use_surrogate=True,
        surrogate_oversample=int(ssot["surrogate_oversample"]),
        surrogate_ucb_kappa=float(ssot["surrogate_ucb_kappa"]),
        surrogate_min_samples=int(ssot["surrogate_min_samples"]),
    )
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    engine.run_batch_iterations(iterations, batch_size=4)
    for elite in archive.get_elites():
        if elite.benchmark is not None and elite.benchmark.valid and elite.candidate_id not in seen_ids:
            pool.append(elite)
            seen_ids.add(elite.candidate_id)

    base_params = {
        "perturbation_weight": float(ssot["perturbation_weight"]),
        "stiffness_decay": 2.5,
        "flight_time_exp": 1.0,
        "ld_exp": 0.5,
        "landing_penalty_slope": 0.75,
    }
    base_scores = [_score_candidate_under_params(c, **base_params) for c in pool]
    base_desc = _top_k_descriptors(pool, base_scores, k=3)
    base_top3_set = set(base_desc["top3_ids"])

    perturbations: List[Tuple[str, str, float]] = [
        ("perturbation_weight_-20pct", "perturbation_weight", base_params["perturbation_weight"] * 0.8),
        ("perturbation_weight_+20pct", "perturbation_weight", base_params["perturbation_weight"] * 1.2),
        ("stiffness_decay_-20pct", "stiffness_decay", base_params["stiffness_decay"] * 0.8),
        ("stiffness_decay_+20pct", "stiffness_decay", base_params["stiffness_decay"] * 1.2),
        ("flight_time_exp_-20pct", "flight_time_exp", base_params["flight_time_exp"] * 0.8),
        ("flight_time_exp_+20pct", "flight_time_exp", base_params["flight_time_exp"] * 1.2),
        ("ld_exp_-20pct", "ld_exp", base_params["ld_exp"] * 0.8),
        ("ld_exp_+20pct", "ld_exp", base_params["ld_exp"] * 1.2),
        ("landing_penalty_slope_-20pct", "landing_penalty_slope", base_params["landing_penalty_slope"] * 0.8),
        ("landing_penalty_slope_+20pct", "landing_penalty_slope", base_params["landing_penalty_slope"] * 1.2),
    ]

    scenarios: Dict[str, Dict[str, Any]] = {}
    rhos: List[float] = []
    taus: List[float] = []
    ar_drifts: List[float] = []
    wl_drifts: List[float] = []
    sm_drifts: List[float] = []

    for sc_name, param_key, new_val in perturbations:
        sc_params = dict(base_params)
        sc_params[param_key] = float(new_val)
        sc_scores = [_score_candidate_under_params(c, **sc_params) for c in pool]
        rho = spearman_rank_corr(base_scores, sc_scores)
        tau = kendall_tau_corr(base_scores, sc_scores)
        sc_desc = _top_k_descriptors(pool, sc_scores, k=3)
        overlap = len(base_top3_set.intersection(sc_desc["top3_ids"])) / float(max(len(base_top3_set), 1))
        d_ar = abs(sc_desc["top3_mean_aspect_ratio"] - base_desc["top3_mean_aspect_ratio"])
        d_wl = abs(sc_desc["top3_mean_wing_loading_kg_m2"] - base_desc["top3_mean_wing_loading_kg_m2"])
        d_sm = abs(sc_desc["top3_mean_static_stability"] - base_desc["top3_mean_static_stability"])

        rhos.append(rho)
        taus.append(tau)
        ar_drifts.append(d_ar)
        wl_drifts.append(d_wl)
        sm_drifts.append(d_sm)

        scenarios[sc_name] = {
            "parameter": param_key,
            "baseline_value": base_params[param_key],
            "perturbed_value": float(new_val),
            "spearman_rho": float(rho),
            "kendall_tau": float(tau),
            "top1_retained": bool(sc_desc["top1_id"] == base_desc["top1_id"]),
            "top3_overlap_frac": float(overlap),
            "top3_aspect_ratio_drift": float(d_ar),
            "top3_wing_loading_drift": float(d_wl),
            "top3_static_stability_drift": float(d_sm),
        }

    provenance = collect_provenance(time.perf_counter() - t_start)
    report: Dict[str, Any] = {
        "seed": int(seed),
        "iterations": int(iterations),
        "pool_size": len(pool),
        "baseline_params": base_params,
        "baseline_top3": base_desc,
        "provenance": provenance,
        "summary": {
            "min_spearman_rho": float(min(rhos)) if rhos else 1.0,
            "mean_spearman_rho": float(np.mean(rhos)) if rhos else 1.0,
            "min_kendall_tau": float(min(taus)) if taus else 1.0,
            "mean_kendall_tau": float(np.mean(taus)) if taus else 1.0,
            "top1_retention_rate": float(
                sum(1 for sc in scenarios.values() if sc["top1_retained"]) / max(len(scenarios), 1)
            ),
            "max_top3_aspect_ratio_drift": float(max(ar_drifts)) if ar_drifts else 0.0,
            "max_top3_wing_loading_drift": float(max(wl_drifts)) if wl_drifts else 0.0,
            "max_top3_static_stability_drift": float(max(sm_drifts)) if sm_drifts else 0.0,
        },
        "scenarios": scenarios,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run +/-20% reward constant sensitivity analysis")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--bootstrap-count", type=int, default=4)
    parser.add_argument("--mcts-iterations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--output", type=str, default="docs/data/reward_sensitivity_report.json")
    args = parser.parse_args()
    rep = run_reward_sensitivity(
        iterations=args.iterations,
        bootstrap_count=args.bootstrap_count,
        mcts_iterations=args.mcts_iterations,
        seed=args.seed,
        duration_s=args.duration_s,
        output_path=Path(args.output),
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
