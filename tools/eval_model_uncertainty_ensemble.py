#!/usr/bin/env python3
"""Issue #147 [5-2]: Model uncertainty ensemble (calibration posterior, VLM grids, Cm_q +/-50%, added mass)
for elite rank stability (Kendall tau / Spearman rho) and lower-quantile robust objective evaluation."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.aero.vlm import CFDCalibrationProfile, VLMPolar, VLMSolver, load_calibration_profile
from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from milcy.origami.layout import OrigamiLayoutParams
from milcy.origami.mcts import MCTSOrigamiGenerator
from milcy.search.mutation import mutate_parametric_config


@dataclass(frozen=True)
class ModelEnsembleMember:
    name: str
    category: str
    calibration: CFDCalibrationProfile
    n_span: int = 10
    n_chord: int = 5
    enable_added_mass: bool = False


class _GridFixedBenchmark(DeterministicFlightBenchmark):
    """DeterministicFlightBenchmark overriding default VLM panel resolution per ensemble member."""

    def __init__(self, *, n_span: int, n_chord: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ensemble_n_span = int(n_span)
        self._ensemble_n_chord = int(n_chord)

    def build_polar(
        self,
        candidate: AircraftCandidate,
        speed_mps: float = 8.0,
        n_span: int = 10,
        n_chord: int = 5,
        layout: Optional[OrigamiLayoutParams] = None,
    ) -> VLMPolar:
        return super().build_polar(
            candidate,
            speed_mps=speed_mps,
            n_span=self._ensemble_n_span,
            n_chord=self._ensemble_n_chord,
            layout=layout,
        )


def build_default_uncertainty_ensemble(
    n_posterior: int = 6,
    seed: int = 42,
    include_added_mass: bool = True,
    base_calibration: Optional[CFDCalibrationProfile] = None,
) -> List[ModelEnsembleMember]:
    """Construct calibration-posterior + VLM-grid + Cm_q +/-50% (+ optional added-mass) model ensemble."""
    base = base_calibration if base_calibration is not None else load_calibration_profile()
    members: List[ModelEnsembleMember] = [
        ModelEnsembleMember(name="nominal_10x5", category="nominal", calibration=base, n_span=10, n_chord=5),
        ModelEnsembleMember(name="vlm_8x4", category="vlm_grid", calibration=base, n_span=8, n_chord=4),
        ModelEnsembleMember(name="vlm_12x6", category="vlm_grid", calibration=base, n_span=12, n_chord=6),
        ModelEnsembleMember(name="vlm_16x8", category="vlm_grid", calibration=base, n_span=16, n_chord=8),
        ModelEnsembleMember(
            name="cm_q_minus50",
            category="damping",
            calibration=replace(base, cm_q_base=base.cm_q_base * 0.5),
            n_span=10,
            n_chord=5,
        ),
        ModelEnsembleMember(
            name="cm_q_plus50",
            category="damping",
            calibration=replace(base, cm_q_base=base.cm_q_base * 1.5),
            n_span=10,
            n_chord=5,
        ),
    ]
    if include_added_mass:
        members.append(
            ModelEnsembleMember(
                name="added_mass_on",
                category="added_mass",
                calibration=base,
                n_span=10,
                n_chord=5,
                enable_added_mass=True,
            )
        )

    rng = np.random.default_rng(seed)
    for k in range(max(0, int(n_posterior))):
        kv = float(np.clip(base.polhamus_kv + rng.normal(0.0, 0.20), 0.30, 2.50))
        cd0_off = float(np.clip(base.cd0_form_offset + rng.normal(0.0, 0.0030), 0.0, 0.030))
        oswald = float(np.clip(base.oswald_efficiency_cap + rng.normal(0.0, 0.08), 0.35, 0.90))
        x_ac = float(np.clip(base.x_ac_shift_c + rng.normal(0.0, 0.015), -0.05, 0.08))
        cal_k = replace(
            base,
            version=f"{base.version}-post{k:02d}",
            polhamus_kv=kv,
            cd0_form_offset=cd0_off,
            oswald_efficiency_cap=oswald,
            x_ac_shift_c=x_ac,
        )
        members.append(
            ModelEnsembleMember(
                name=f"posterior_{k:02d}",
                category="posterior",
                calibration=cal_k,
                n_span=10,
                n_chord=5,
            )
        )
    return members


def compute_robust_quantile_scores(
    score_matrix: np.ndarray,
    quantile: float = 0.10,
) -> Dict[str, np.ndarray]:
    """Compute lower-quantile (e.g. q10/q25) robust objective summaries across ensemble members (axis=1)."""
    mat = np.asarray(score_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"score_matrix must be 2D (n_designs, n_members), got shape {mat.shape}")
    q = float(quantile)
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    return {
        "robust_quantile": np.quantile(mat, q, axis=1),
        "q10": np.quantile(mat, 0.10, axis=1),
        "q25": np.quantile(mat, 0.25, axis=1),
        "mean": np.mean(mat, axis=1),
        "std": np.std(mat, axis=1),
        "min": np.min(mat, axis=1),
    }


def _collect_candidates(n_designs: int, seed: int, strict_v2: bool = False) -> List[AircraftCandidate]:
    adapter = OrigamiAdapter(strict_v2=strict_v2)
    mcts = MCTSOrigamiGenerator(adapter=adapter, seed=seed)
    cands = list(mcts.search_valid_candidates(iterations=max(n_designs * 5, 25), top_k=max(n_designs * 2, n_designs + 4)))
    rng = random.Random(seed + 2027)
    base_cfg = ParametricOrigamiConfig()
    attempts = 0
    while len(cands) < max(n_designs * 2, n_designs + 4) and attempts < max(n_designs * 12, 40):
        attempts += 1
        cfg = mutate_parametric_config(base_cfg, rng=rng, strict_v2=strict_v2)
        cand = adapter.compile_candidate(cfg, candidate_id=f"ens_{attempts:03d}")
        if bool(cand.metadata.get("tier0_valid", False)):
            cands.append(cand)
    return cands


def _safe_rank_corrs(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return (1.0, 1.0)
    return (float(kendalltau(x, y).statistic), float(spearmanr(x, y).statistic))


def evaluate_model_uncertainty_ensemble(
    n_designs: int = 12,
    n_posterior: int = 6,
    seed: int = 42,
    strict_v2: bool = False,
    robust_quantile: float = 0.10,
    include_added_mass: bool = True,
    candidates: Optional[Sequence[AircraftCandidate]] = None,
    members: Optional[Sequence[ModelEnsembleMember]] = None,
) -> Dict[str, Any]:
    """Evaluate a pool of designs across a model-uncertainty ensemble and compute rank stability + robust scores."""
    ens = list(members) if members is not None else build_default_uncertainty_ensemble(
        n_posterior=n_posterior,
        seed=seed,
        include_added_mass=include_added_mass,
    )
    if not ens:
        raise ValueError("Ensemble must contain at least one member")

    benchmarks = [
        _GridFixedBenchmark(
            n_span=m.n_span,
            n_chord=m.n_chord,
            device="cpu",
            vlm_solver=VLMSolver(device="cpu", calibration=m.calibration),
            flight_sim=LightweightFlight6DoF(device="cpu", enable_added_mass=m.enable_added_mass),
        )
        for m in ens
    ]

    pool = list(candidates) if candidates is not None else _collect_candidates(n_designs, seed, strict_v2=strict_v2)
    selected_ids: List[str] = []
    score_rows: List[List[float]] = []
    dist_rows: List[List[float]] = []

    for idx, cand in enumerate(pool):
        if candidates is None and len(selected_ids) >= n_designs:
            break
        if cand.geometry is None:
            continue
        res0 = benchmarks[0].evaluate_candidate(cand)
        if not res0.valid:
            continue
        row_s = [float(res0.composite_score)]
        row_d = [float(res0.mid_speed.distance_m)]
        for bench in benchmarks[1:]:
            res_m = bench.evaluate_candidate(cand)
            row_s.append(float(res_m.composite_score) if res_m.valid else 0.0)
            row_d.append(float(res_m.mid_speed.distance_m) if res_m.valid else 0.0)
        selected_ids.append(cand.candidate_id or f"design_{idx:02d}")
        score_rows.append(row_s)
        dist_rows.append(row_d)

    score_mat = np.asarray(score_rows, dtype=np.float64) if score_rows else np.zeros((0, len(ens)), dtype=np.float64)
    dist_mat = np.asarray(dist_rows, dtype=np.float64) if dist_rows else np.zeros((0, len(ens)), dtype=np.float64)

    n_eval = score_mat.shape[0]
    n_mem = len(ens)
    vs_nominal: List[Dict[str, Any]] = []
    for j in range(1, n_mem):
        kt, sp = _safe_rank_corrs(score_mat[:, 0], score_mat[:, j])
        vs_nominal.append(
            {
                "member": ens[j].name,
                "category": ens[j].category,
                "kendall_tau": kt,
                "spearman_rho": sp,
                "mean_score_delta": float(np.mean(score_mat[:, j] - score_mat[:, 0])) if n_eval else 0.0,
            }
        )

    pairwise_kt: List[float] = []
    pairwise_sp: List[float] = []
    for i in range(n_mem):
        for j in range(i + 1, n_mem):
            kt, sp = _safe_rank_corrs(score_mat[:, i], score_mat[:, j])
            pairwise_kt.append(kt)
            pairwise_sp.append(sp)

    robust = compute_robust_quantile_scores(score_mat, quantile=robust_quantile) if n_eval else {
        k: np.zeros(0, dtype=np.float64) for k in ("robust_quantile", "q10", "q25", "mean", "std", "min")
    }
    nom_vs_rob_kt, nom_vs_rob_sp = _safe_rank_corrs(score_mat[:, 0], robust["robust_quantile"]) if n_eval else (1.0, 1.0)

    top_k = min(3, n_eval)
    if top_k > 0:
        nom_top = set(np.argsort(-score_mat[:, 0])[:top_k].tolist())
        rob_top = set(np.argsort(-robust["robust_quantile"])[:top_k].tolist())
        top_k_overlap = len(nom_top & rob_top) / float(top_k)
    else:
        top_k_overlap = 0.0

    mean_kt_vs_nom = float(np.mean([r["kendall_tau"] for r in vs_nominal])) if vs_nominal else 1.0
    min_kt_vs_nom = float(np.min([r["kendall_tau"] for r in vs_nominal])) if vs_nominal else 1.0

    designs_summary = [
        {
            "candidate_id": selected_ids[i],
            "nominal_score": float(score_mat[i, 0]),
            "robust_quantile_score": float(robust["robust_quantile"][i]),
            "q10_score": float(robust["q10"][i]),
            "q25_score": float(robust["q25"][i]),
            "mean_score": float(robust["mean"][i]),
            "std_score": float(robust["std"][i]),
            "min_score": float(robust["min"][i]),
            "nominal_mid_distance_m": float(dist_mat[i, 0]),
            "q10_mid_distance_m": float(np.quantile(dist_mat[i], 0.10)),
        }
        for i in range(n_eval)
    ]

    return {
        "n_evaluated": n_eval,
        "n_members": n_mem,
        "seed": int(seed),
        "strict_v2": bool(strict_v2),
        "robust_quantile": float(robust_quantile),
        "member_names": [m.name for m in ens],
        "mean_kendall_tau_vs_nominal": mean_kt_vs_nom,
        "min_kendall_tau_vs_nominal": min_kt_vs_nom,
        "mean_pairwise_kendall_tau": float(np.mean(pairwise_kt)) if pairwise_kt else 1.0,
        "min_pairwise_kendall_tau": float(np.min(pairwise_kt)) if pairwise_kt else 1.0,
        "mean_pairwise_spearman_rho": float(np.mean(pairwise_sp)) if pairwise_sp else 1.0,
        "nominal_vs_robust_kendall_tau": nom_vs_rob_kt,
        "nominal_vs_robust_spearman_rho": nom_vs_rob_sp,
        "top_k_overlap": top_k_overlap,
        "passes_kendall_tau_070": bool(mean_kt_vs_nom >= 0.70),
        "vs_nominal": vs_nominal,
        "designs": designs_summary,
        "member_configs": [
            {
                "name": m.name,
                "category": m.category,
                "n_span": m.n_span,
                "n_chord": m.n_chord,
                "enable_added_mass": m.enable_added_mass,
                "calibration": asdict(m.calibration),
            }
            for m in ens
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate model-uncertainty ensemble rank stability and robust quantiles.")
    parser.add_argument("--n-designs", type=int, default=12, help="Number of feasible A4 designs to evaluate.")
    parser.add_argument("--n-posterior", type=int, default=6, help="Number of calibration posterior draws.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--strict-v2", action="store_true", help="Use strict_v2 hand-foldable geometry gate.")
    parser.add_argument("--robust-quantile", type=float, default=0.10, help="Lower quantile for robust objective (default: 0.10).")
    parser.add_argument("--no-added-mass", action="store_true", help="Exclude added_mass_on ensemble member.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    res = evaluate_model_uncertainty_ensemble(
        n_designs=args.n_designs,
        n_posterior=args.n_posterior,
        seed=args.seed,
        strict_v2=args.strict_v2,
        robust_quantile=args.robust_quantile,
        include_added_mass=not args.no_added_mass,
    )
    print(
        f"Evaluated {res['n_evaluated']} designs x {res['n_members']} models | "
        f"mean tau(vs nom)={res['mean_kendall_tau_vs_nominal']:.4f} (min={res['min_kendall_tau_vs_nominal']:.4f}) | "
        f"pairwise tau={res['mean_pairwise_kendall_tau']:.4f}, rho={res['mean_pairwise_spearman_rho']:.4f} | "
        f"nom-vs-q{int(round(res['robust_quantile']*100))} tau={res['nominal_vs_robust_kendall_tau']:.4f} | "
        f"pass(>=0.70)={res['passes_kendall_tau_070']}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
