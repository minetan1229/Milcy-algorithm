"""Milcy-algorithm headless CUI entry point (MCTS -> VLM+6DoF MAP-Elites -> Trim -> Robustness)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer


def run_pipeline(
    iterations: int = 30,
    seed: int = 42,
    output_dir: str = "output/milcy",
    top_k: int = 3,
    trim_iterations: int = 10,
    bootstrap_count: int = 5,
    mcts_iterations: int = 20,
    grid_bins: Tuple[int, int, int] = (10, 10, 10),
    grid_ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.10, 0.35),
        (0.10, 0.95),
        (0.30, 1.50),
    ),
) -> Dict[str, Any]:
    """Execute the full 4-stage Milcy morphogenetic QD pipeline."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    adapter = OrigamiAdapter()
    benchmark = DeterministicFlightBenchmark()
    archive = MAPElitesGridArchive(bins=grid_bins, ranges=grid_ranges)
    engine = MAPElitesEngine(archive=archive, benchmark=benchmark, adapter=adapter, seed=seed)

    # Stage 1 & 2: MCTS bootstrap + 3D MAP-Elites illumination (VLM + lightweight 6DoF)
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    engine.run_iterations(iterations)

    # Stage 3: Nelder-Mead local trim on top-k elites
    all_elites = sorted(archive.get_elites(), key=lambda c: c.benchmark.composite_score if c.benchmark else 0.0, reverse=True)
    elites = all_elites[:top_k]
    trimmer = NelderMeadTrimOptimizer(benchmark=benchmark, adapter=adapter, max_iter=trim_iterations)
    evaluator = RobustnessEvaluator(benchmark=benchmark)

    exported = []
    for elite in elites:
        trim_res = trimmer.optimize_trim(elite)
        cand = getattr(trim_res, 'optimized_candidate', None) or getattr(trim_res, 'trimmed_candidate', None) or elite
        rob = evaluator.evaluate(cand, seed=seed)
        entry = {
            "candidate_id": cand.candidate_id,
            "composite_score": cand.benchmark.composite_score if cand.benchmark else 0.0,
            "robustness_score": rob.overall_robustness_score,
            "vlm_polar": cand.metadata.get("vlm_polar", {}),
            "config": asdict(cand.config),
        }
        exported.append(entry)

    summary = {
        "seed": seed,
        "iterations": iterations,
        "archive_elites": len(archive.get_elites()),
        "coverage": archive.coverage(),
        "top_results": exported,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milcy-algorithm 4-stage QD pipeline (VLM + 6DoF)")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="output/milcy")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--trim-iterations", type=int, default=10)
    parser.add_argument("--bootstrap-count", type=int, default=5)
    parser.add_argument("--mcts-iterations", type=int, default=20)
    args = parser.parse_args()

    res = run_pipeline(
        iterations=args.iterations,
        seed=args.seed,
        output_dir=args.output_dir,
        top_k=args.top_k,
        trim_iterations=args.trim_iterations,
        bootstrap_count=args.bootstrap_count,
        mcts_iterations=args.mcts_iterations,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
