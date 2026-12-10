#!/usr/bin/env python3
"""High-resolution VLM grid convergence sweep (8x4..24x12) and Stage 2/Stage 4 grid SSOT validation (Issue #96 / SHN-05)."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from milcy.aero.aero_model import evaluate_attached_aero
from milcy.aero.benchmark import DeterministicFlightBenchmark
import inspect
from milcy.eval.robustness import (
    STAGE4_DEFAULT_N_CHORD,
    STAGE4_DEFAULT_N_SPAN,
    RobustnessEvaluator,
)
from milcy.interfaces import AircraftCandidate, ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from tools.run_paper_benchmarks import (
    ARCHIVE_BINS,
    ARCHIVE_RANGES,
    _sample_uniform_random_config,
    reference_hand_designs,
)

DEFAULT_GRIDS: Tuple[Tuple[int, int], ...] = (
    (8, 4),
    (10, 5),
    (12, 6),
    (16, 8),
    (20, 10),
    (24, 12),
)


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _average_ranks(values: Sequence[float]) -> List[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation coefficient."""
    if len(x) != len(y) or len(x) < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 0.0 or vy <= 0.0:
        return 1.0 if vx == vy == 0.0 else 0.0
    return float(cov / math.sqrt(vx * vy))


def collect_benchmark_airframes(
    *,
    seed: int = 42,
    search_iterations: int = 36,
    top_elites: int = 10,
) -> List[Tuple[str, str, ParametricOrigamiConfig]]:
    """Collect the 3 hand-designed reference airframes plus top-N legal pure-A4 80gsm elites."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu")
    airframes: List[Tuple[str, str, ParametricOrigamiConfig]] = []
    for name, cfg in reference_hand_designs().items():
        airframes.append((name, "reference", cfg))

    archive = MAPElitesGridArchive(bins=ARCHIVE_BINS, ranges=ARCHIVE_RANGES)
    engine = MAPElitesEngine(
        archive=archive,
        adapter=adapter,
        benchmark=bench,
        seed=seed,
        use_surrogate=True,
    )
    engine.bootstrap_population(count=5, mcts_iterations=18)
    engine.run_batch_iterations(iterations=search_iterations, batch_size=4)
    elites: List[AircraftCandidate] = sorted(
        archive.get_elites(),
        key=lambda c: float(c.benchmark.composite_score) if c.benchmark is not None else 0.0,
        reverse=True,
    )

    seen_sigs = set()
    chosen_elites: List[ParametricOrigamiConfig] = []
    for cand in elites:
        if cand.config is None:
            continue
        sig = (
            cand.config.nose.fold_count,
            round(cand.config.nose.taper_ratio, 3),
            round(cand.config.wing.wingspan_ratio, 3),
            round(cand.config.wing.dihedral_deg, 2),
        )
        if sig in seen_sigs:
            continue
        ok, _ = validate_tier0(cand)
        if not ok:
            continue
        seen_sigs.add(sig)
        chosen_elites.append(cand.config)
        if len(chosen_elites) >= top_elites:
            break

    # Supplement with deterministic legal pure-A4 configs if archive had fewer than top_elites unique cells
    rng = random.Random(seed + 999)
    attempts = 0
    while len(chosen_elites) < top_elites and attempts < 400:
        attempts += 1
        cfg = _sample_uniform_random_config(rng)
        cand = adapter.compile_candidate(cfg, candidate_id=f"supp-{attempts}")
        ok, _ = validate_tier0(cand)
        if not ok:
            continue
        res = bench.evaluate_candidate(cand)
        if not res.valid or res.composite_score <= 0.0:
            continue
        chosen_elites.append(cfg)

    for idx, cfg in enumerate(chosen_elites[:top_elites], start=1):
        airframes.append((f"elite_{idx:02d}", "elite", cfg))
    return airframes


def run_vlm_grid_convergence(
    *,
    grids: Sequence[Tuple[int, int]] = DEFAULT_GRIDS,
    seed: int = 42,
    search_iterations: int = 36,
    top_elites: int = 10,
    rho_threshold: float = 0.95,
) -> Dict[str, Any]:
    """Run VLM grid convergence sweep and compute Spearman rank correlations vs the finest grid."""
    adapter = OrigamiAdapter()
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002, device="cpu")
    airframes = collect_benchmark_airframes(
        seed=seed, search_iterations=search_iterations, top_elites=top_elites
    )
    compiled = [
        (aid, group, adapter.compile_candidate(cfg, candidate_id=aid))
        for aid, group, cfg in airframes
    ]

    alpha_ref_rad = math.radians(6.0)
    records_by_grid: Dict[str, List[Dict[str, Any]]] = {}

    for ns, nc in grids:
        label = f"{ns}x{nc}"
        rob_eval = RobustnessEvaluator(
            benchmark=bench, duration_s=6.0, dt=0.002, device="cpu", n_span=ns, n_chord=nc
        )
        grid_rows: List[Dict[str, Any]] = []
        for aid, group, cand in compiled:
            pol = bench.build_polar(cand, speed_mps=8.0, n_span=ns, n_chord=nc)
            cl_lin = float(pol.cl0 + pol.cl_alpha * alpha_ref_rad)
            cm_lin = float(pol.cm0 + pol.cm_alpha * alpha_ref_rad)
            x_ac_rel = float(pol.cm_alpha / max(abs(pol.cl_alpha), 0.2))
            cl_v, _, cd_v, cm_v = evaluate_attached_aero(
                alpha=alpha_ref_rad,
                cl_lin=cl_lin,
                cm_lin=cm_lin,
                cd0=float(pol.cd0),
                induced_k=float(pol.induced_k),
                polhamus_kv=float(pol.polhamus_kv),
                x_ac_rel=x_ac_rel,
                polhamus_cm_coeff=float(pol.polhamus_cm_coeff),
                cl_max=float(pol.cl_max),
            )
            cl_ref, cd_ref, cm_ref = float(cl_v), float(cd_v), float(cm_v)
            sm = float(pol.static_margin_norm)

            res = bench.evaluate_high_fidelity(cand, n_span=ns, n_chord=nc)
            dist_avg = 0.5 * (float(res.low_speed.distance_m) + float(res.mid_speed.distance_m))
            rob = rob_eval.evaluate(cand, seed=seed)

            grid_rows.append(
                {
                    "airframe_id": aid,
                    "group": group,
                    "n_span": ns,
                    "n_chord": nc,
                    "CL": round(cl_ref, 6),
                    "CD": round(cd_ref, 6),
                    "Cm": round(cm_ref, 6),
                    "SM": round(sm, 6),
                    "cl0": round(float(pol.cl0), 6),
                    "cd0": round(float(pol.cd0), 6),
                    "cm_alpha": round(float(pol.cm_alpha), 6),
                    "distance_m": round(dist_avg, 6),
                    "distance_low_m": round(float(res.low_speed.distance_m), 6),
                    "distance_mid_m": round(float(res.mid_speed.distance_m), 6),
                    "composite_score": round(float(res.composite_score), 6),
                    "robustness_score": round(float(rob.overall_robustness_score), 6),
                }
            )
        records_by_grid[label] = grid_rows

    finest_label = f"{grids[-1][0]}x{grids[-1][1]}"
    finest_rows = records_by_grid[finest_label]
    metrics = ("CL", "CD", "Cm", "SM", "distance_m", "composite_score", "robustness_score")

    rank_correlations: Dict[str, Dict[str, float]] = {}
    min_resolution_rho_ge_threshold: Dict[str, Optional[str]] = {m: None for m in metrics}
    min_overall_resolution: Optional[str] = None

    canonical_labels = [
        f"{ns}x{nc}" for ns, nc in grids if (ns, nc) != (10, 5)
    ] or [f"{ns}x{nc}" for ns, nc in grids]
    canonical_set = set(canonical_labels)

    for ns, nc in grids:
        label = f"{ns}x{nc}"
        rows = records_by_grid[label]
        corrs: Dict[str, float] = {}
        for m in metrics:
            rho = spearman_rho([r[m] for r in rows], [r[m] for r in finest_rows])
            corrs[m] = round(float(rho), 6)
            if label in canonical_set and min_resolution_rho_ge_threshold[m] is None and rho >= rho_threshold:
                min_resolution_rho_ge_threshold[m] = label
        rank_correlations[label] = corrs
        if label in canonical_set and min_overall_resolution is None and all(corrs[m] >= rho_threshold for m in ("distance_m", "robustness_score")):
            min_overall_resolution = label

    return {
        "schema_version": "1.0",
        "issue": "#96",
        "git_commit": _git_short_commit(),
        "seed": seed,
        "alpha_ref_deg": 6.0,
        "rho_threshold": rho_threshold,
        "stage_grid_ssot": {
            "stage2_default": f"{inspect.signature(DeterministicFlightBenchmark.build_polar).parameters['n_span'].default}x{inspect.signature(DeterministicFlightBenchmark.build_polar).parameters['n_chord'].default}",
            "stage4_default": f"{STAGE4_DEFAULT_N_SPAN}x{STAGE4_DEFAULT_N_CHORD}",
        },
        "grids": canonical_labels,
        "evaluated_grids": [f"{ns}x{nc}" for ns, nc in grids],
        "reference_grid": finest_label,
        "airframe_count": len(compiled),
        "reference_count": sum(1 for _, g, _ in compiled if g == "reference"),
        "elite_count": sum(1 for _, g, _ in compiled if g == "elite"),
        "rank_correlations_vs_reference": rank_correlations,
        "min_resolution_achieving_threshold": {
            "per_metric": min_resolution_rho_ge_threshold,
            "flight_and_robustness": min_overall_resolution,
        },
        "results_by_grid": records_by_grid,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLM grid convergence sweep (8x4..24x12).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-iterations", type=int, default=36)
    parser.add_argument("--top-elites", type=int, default=10)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "docs" / "data" / "vlm_grid_convergence.json")
    args = parser.parse_args()

    report = run_vlm_grid_convergence(
        seed=args.seed,
        search_iterations=args.search_iterations,
        top_elites=args.top_elites,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} ({report['airframe_count']} airframes x {len(report['grids'])} grids)")
    print("Rank correlations vs", report["reference_grid"], ":")
    for g, corrs in report["rank_correlations_vs_reference"].items():
        print(f"  {g}: dist={corrs['distance_m']:.4f}, rob={corrs['robustness_score']:.4f}, CL={corrs['CL']:.4f}, CD={corrs['CD']:.4f}, Cm={corrs['Cm']:.4f}, SM={corrs['SM']:.4f}")
    print("Min resolution (rho >= 0.95) for flight & robustness:", report["min_resolution_achieving_threshold"]["flight_and_robustness"])


if __name__ == "__main__":
    main()
