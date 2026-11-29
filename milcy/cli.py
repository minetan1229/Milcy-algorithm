"""Milcy-algorithm headless CUI entry point (MCTS -> VLM+6DoF MAP-Elites -> Trim -> Robustness)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.calibration import CalibrationProfile
from milcy.eval.robustness import RobustnessEvaluator
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"


def _load_yaml_config(config_path: Optional[str]) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def run_pipeline(
    iterations: int = 30,
    seed: int = 42,
    output_dir: str = "output/milcy",
    top_k: int = 3,
    trim_iterations: int = 10,
    bootstrap_count: int = 5,
    mcts_iterations: int = 20,
    config_path: Optional[str] = None,
    device: str = "auto",
    batch_size: int = 8,
    grid_bins: Optional[Tuple[int, int, int]] = None,
    grid_ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Execute the full 4-stage Milcy morphogenetic QD pipeline."""
    cfg = _load_yaml_config(config_path)
    me_cfg = cfg.get("map_elites", {})
    bench_cfg = cfg.get("benchmark", {})
    trim_cfg = cfg.get("trim", {})
    surr_cfg = cfg.get("surrogate", {})

    bins = grid_bins or tuple(int(x) for x in me_cfg.get("bins", [6, 6, 6]))  # type: ignore[assignment]
    if grid_ranges is None:
        wl = tuple(float(x) for x in me_cfg.get("wing_loading_range", [0.13, 0.19]))
        st = tuple(float(x) for x in me_cfg.get("stability_range", [0.00, 0.85]))
        ar = tuple(float(x) for x in me_cfg.get("aspect_ratio_range", [0.60, 0.95]))
        ranges = (wl, st, ar)
    else:
        ranges = grid_ranges

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    adapter = OrigamiAdapter()
    cal_profile = None
    cal_path_raw = bench_cfg.get("calibration_path")
    if cal_path_raw:
        cal_p = Path(str(cal_path_raw))
        if cal_p.exists():
            cal_profile = CalibrationProfile.from_yaml(cal_p)

    benchmark = DeterministicFlightBenchmark(
        duration_s=float(bench_cfg.get("duration_s", 6.0)),
        dt=float(bench_cfg.get("dt", 0.002)),
        device=device,
        perturbation_weight=float(bench_cfg.get("perturbation_weight", 0.25)),
        calibration=cal_profile,
    )
    archive = MAPElitesGridArchive(bins=bins, ranges=ranges)
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=benchmark,
        adapter=adapter,
        seed=seed,
        use_surrogate=bool(surr_cfg.get("enabled", True)),
        surrogate_oversample=int(surr_cfg.get("oversample", 3)),
        surrogate_ucb_kappa=float(surr_cfg.get("ucb_kappa", 0.5)),
        surrogate_min_samples=int(surr_cfg.get("min_samples", 12)),
    )

    # Stage 1 & 2: MCTS bootstrap + 3D MAP-Elites illumination (VLM + lightweight 6DoF)
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    if hasattr(engine, 'run_batch_iterations') and batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)

    # Stage 3: Nelder-Mead local trim on top-k elites
    all_elites = sorted(
        archive.get_elites(),
        key=lambda c: c.benchmark.composite_score if c.benchmark else 0.0,
        reverse=True,
    )
    elites = all_elites[:top_k]
    elevon_bounds = tuple(float(x) for x in trim_cfg.get("elevon_bounds", [-4.0, 8.0]))
    dihedral_bounds = tuple(float(x) for x in trim_cfg.get("dihedral_bounds", [0.0, 8.0]))
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=benchmark,
        max_iter=trim_iterations,
        elevon_bounds=(elevon_bounds[0], elevon_bounds[1]),
        dihedral_bounds=(dihedral_bounds[0], dihedral_bounds[1]),
    )
    evaluator = RobustnessEvaluator(benchmark=benchmark)

    exported = []
    for elite in elites:
        trimmer.optimize_trim(elite)
        benchmark.evaluate_high_fidelity(elite)
        rob = evaluator.evaluate(elite, seed=seed)
        entry = {
            "candidate_id": elite.candidate_id,
            "composite_score": elite.benchmark.composite_score if elite.benchmark else 0.0,
            "robustness_score": rob.overall_robustness_score,
            "descriptor": asdict(elite.descriptor) if elite.descriptor else {},
            "vlm_polar": dict(elite.metadata.get("vlm_polar", {})),
            "config": asdict(elite.config),
        }
        exported.append(entry)

    # Re-sort descending after trim optimization so rank order matches final composite_score
    exported.sort(key=lambda e: float(e["composite_score"]), reverse=True)

    # Export individual elite_rank{i}_{cid}.json files for tools/view_milcy_elite.py compatibility
    for rank, entry in enumerate(exported, start=1):
        cid = entry["candidate_id"]
        (out / f"elite_rank{rank}_{cid}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {
        "seed": seed,
        "backend": benchmark.sim.backend.name,
        "iterations": iterations,
        "archive_elites": len(archive.get_elites()),
        "coverage": archive.coverage(),
        "top_results": exported,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milcy-algorithm 4-stage QD pipeline (VLM + 6DoF)")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute backend")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for vectorized/GPU evaluation")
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
        config_path=args.config,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
