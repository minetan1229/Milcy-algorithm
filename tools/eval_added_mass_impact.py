#!/usr/bin/env python3
"""Issue #147 [2-3]: Evaluate 3D low-AR flat-plate added-mass impact on 6DoF flight and design ranking."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF, compute_low_ar_added_mass_inertia
from milcy.aero.vlm import VLMSolver
from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.mutation import mutate_parametric_config


@dataclass
class AddedMassCaseResult:
    name: str
    mass_kg: float
    m_yy_add_kg: float
    added_mass_ratio: float
    ixx_add_ratio: float
    izz_add_ratio: float
    mid_distance_off_m: float
    mid_distance_on_m: float
    mid_distance_delta_m: float
    mid_distance_rel_pct: float
    score_off: float
    score_on: float


def _collect_feasible_candidates(n_designs: int, seed: int, strict_v2: bool = False) -> List[AircraftCandidate]:
    adapter = OrigamiAdapter(strict_v2=strict_v2)
    mcts = MCTSOrigamiGenerator(adapter=adapter, seed=seed)
    cands = list(mcts.search_valid_candidates(iterations=max(n_designs * 5, 25), top_k=n_designs))

    rng = random.Random(seed + 1009)
    base_cfg = ParametricOrigamiConfig()
    attempts = 0
    while len(cands) < n_designs and attempts < max(n_designs * 12, 40):
        attempts += 1
        cfg = mutate_parametric_config(base_cfg, rng=rng, strict_v2=strict_v2)
        cand = adapter.compile_candidate(cfg, candidate_id=f"mut_{attempts:03d}")
        if bool(cand.metadata.get("tier0_valid", False)):
            cands.append(cand)
    return cands[:n_designs]


def evaluate_added_mass_impact(
    n_designs: int = 16,
    seed: int = 42,
    strict_v2: bool = False,
    candidates: Optional[Sequence[AircraftCandidate]] = None,
) -> Dict[str, Any]:
    """Compare baseline (enable_added_mass=False) vs added-mass (True) across feasible A4 designs."""
    vlm = VLMSolver(device="cpu")
    sim_off = LightweightFlight6DoF(device="cpu", enable_added_mass=False)
    sim_on = LightweightFlight6DoF(device="cpu", enable_added_mass=True)
    bench_off = DeterministicFlightBenchmark(device="cpu", vlm_solver=vlm, flight_sim=sim_off)
    bench_on = DeterministicFlightBenchmark(device="cpu", vlm_solver=vlm, flight_sim=sim_on)

    pool = list(candidates) if candidates is not None else _collect_feasible_candidates(max(n_designs * 2, n_designs + 4), seed, strict_v2=strict_v2)
    cases: List[AddedMassCaseResult] = []
    for idx, cand in enumerate(pool):
        if candidates is None and len(cases) >= n_designs:
            break
        if cand.geometry is None:
            continue
        res_off = bench_off.evaluate_candidate(cand)
        res_on = bench_on.evaluate_candidate(cand)
        if not (res_off.valid and res_on.valid):
            continue
        geom = cand.geometry
        pol = bench_off.build_polar(cand)
        m_yy, ixx_a, izz_a = compute_low_ar_added_mass_inertia(
            sim_off.rho,
            pol.ref_area_m2,
            pol.ref_chord_m,
            pol.ref_span_m,
        )
        mass = max(float(geom.mass_kg), 1.0e-6)
        ixx = max(float(geom.inertia_kg_m2[0]), 1.0e-9)
        izz = max(float(geom.inertia_kg_m2[2]), 1.0e-9)
        d_off = float(res_off.mid_speed.distance_m)
        d_on = float(res_on.mid_speed.distance_m)
        delta = d_on - d_off
        rel_pct = (100.0 * delta / d_off) if d_off > 1.0e-6 else 0.0
        cases.append(
            AddedMassCaseResult(
                name=cand.candidate_id or f"design_{idx:02d}",
                mass_kg=mass,
                m_yy_add_kg=m_yy,
                added_mass_ratio=m_yy / mass,
                ixx_add_ratio=ixx_a / ixx,
                izz_add_ratio=izz_a / izz,
                mid_distance_off_m=d_off,
                mid_distance_on_m=d_on,
                mid_distance_delta_m=delta,
                mid_distance_rel_pct=rel_pct,
                score_off=float(res_off.composite_score),
                score_on=float(res_on.composite_score),
            )
        )

    dist_off = np.array([c.mid_distance_off_m for c in cases], dtype=np.float64)
    dist_on = np.array([c.mid_distance_on_m for c in cases], dtype=np.float64)
    score_off = np.array([c.score_off for c in cases], dtype=np.float64)
    score_on = np.array([c.score_on for c in cases], dtype=np.float64)

    def _safe_corr(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
            return (1.0, 1.0)
        return (float(spearmanr(x, y).statistic), float(kendalltau(x, y).statistic))

    dist_spearman, dist_kendall = _safe_corr(dist_off, dist_on)
    score_spearman, score_kendall = _safe_corr(score_off, score_on)

    return {
        "n_evaluated": len(cases),
        "seed": int(seed),
        "strict_v2": bool(strict_v2),
        "mean_added_mass_ratio": float(np.mean([c.added_mass_ratio for c in cases])) if cases else 0.0,
        "mean_ixx_add_ratio": float(np.mean([c.ixx_add_ratio for c in cases])) if cases else 0.0,
        "mean_izz_add_ratio": float(np.mean([c.izz_add_ratio for c in cases])) if cases else 0.0,
        "mean_distance_delta_m": float(np.mean([c.mid_distance_delta_m for c in cases])) if cases else 0.0,
        "mean_distance_rel_pct": float(np.mean([c.mid_distance_rel_pct for c in cases])) if cases else 0.0,
        "max_abs_distance_rel_pct": float(np.max(np.abs([c.mid_distance_rel_pct for c in cases]))) if cases else 0.0,
        "distance_spearman_rho": dist_spearman,
        "distance_kendall_tau": dist_kendall,
        "score_spearman_rho": score_spearman,
        "score_kendall_tau": score_kendall,
        "cases": [asdict(c) for c in cases],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate 3D low-AR added-mass impact on 6DoF flight & ranking.")
    parser.add_argument("--n-designs", type=int, default=16, help="Number of feasible A4 designs to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--strict-v2", action="store_true", help="Use strict_v2 hand-foldable geometry gate.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    result = evaluate_added_mass_impact(n_designs=args.n_designs, seed=args.seed, strict_v2=args.strict_v2)
    print(
        f"Evaluated {result['n_evaluated']} designs | "
        f"mean m_yy/m={result['mean_added_mass_ratio']:.2f} | "
        f"mean dDist={result['mean_distance_delta_m']:+.3f}m ({result['mean_distance_rel_pct']:+.2f}%) | "
        f"dist rho={result['distance_spearman_rho']:.4f}, tau={result['distance_kendall_tau']:.4f} | "
        f"score rho={result['score_spearman_rho']:.4f}, tau={result['score_kendall_tau']:.4f}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
