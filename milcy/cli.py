"""Milcy-algorithm headless CUI entry point (MCTS -> VLM+6DoF MAP-Elites -> Trim -> Robustness)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import mutate_parametric_config
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"


def _load_yaml_config(config_path: Optional[str]) -> Dict[str, Any]:
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
    else:
        path = DEFAULT_CONFIG_PATH
        if not path.exists():
            return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _bootstrap_random_population(engine: MAPElitesEngine, count: int) -> None:
    """Seed archive/islands via deterministic random parametric sampling without invoking MCTS."""
    target_n, seeded, evaluated = max(1, int(count)), 0, 0
    for idx in range(target_n):
        if evaluated >= target_n:
            break
        cfg = ParametricOrigamiConfig() if (idx == target_n - 1 and not engine.archive.cells) else mutate_parametric_config(ParametricOrigamiConfig(), mutation_rate=1.0, rng=engine.rng)
        cand = engine.adapter.compile_candidate(cfg, candidate_id=f"rand-seed-{idx:03d}", include_macro=True)
        if not validate_tier0(cand)[0]:
            engine.surrogate.observe(cand.config, 0.0, feasible=False)
            continue
        b = engine.benchmark.evaluate_candidate(cand)
        evaluated += 1
        engine.surrogate.observe(cand.config, b.composite_score if b.valid else 0.0, feasible=b.valid)
        engine.archive.add_candidate(cand)
        if cand.descriptor is not None and b.valid:
            engine._update_island(seeded % engine.num_islands, cand)
            seeded += 1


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
    use_surrogate: Optional[bool] = None,
    perturbation_weight: Optional[float] = None,
    use_mcts: bool = True,
    use_trim: bool = True,
) -> Dict[str, Any]:
    """Execute the full 4-stage Milcy morphogenetic QD pipeline."""
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if int(iterations) < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations!r}")
    if int(bootstrap_count) < 0:
        raise ValueError(f"bootstrap_count must be >= 0, got {bootstrap_count!r}")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if int(mcts_iterations) < 0:
        raise ValueError(f"mcts_iterations must be >= 0, got {mcts_iterations!r}")
    if int(trim_iterations) < 0:
        raise ValueError(f"trim_iterations must be >= 0, got {trim_iterations!r}")
    cfg = _load_yaml_config(config_path)
    me_cfg = cfg.get("map_elites", {})
    bench_cfg = cfg.get("benchmark", {})
    trim_cfg = cfg.get("trim", {})
    surr_cfg = cfg.get("surrogate", {})

    if grid_bins is not None:
        bins: Tuple[int, int, int] = grid_bins
    else:
        raw_bins = [int(x) for x in me_cfg.get("bins", [6, 6, 6])]
        bins = (raw_bins[0], raw_bins[1], raw_bins[2])
    if grid_ranges is None:
        wl_raw = [float(x) for x in me_cfg.get("wing_loading_range", [0.14, 0.24])]
        st_raw = [float(x) for x in me_cfg.get("stability_range", [0.10, 0.65])]
        ar_raw = [float(x) for x in me_cfg.get("aspect_ratio_range", [0.62, 1.25])]
        ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
            (wl_raw[0], wl_raw[1]),
            (st_raw[0], st_raw[1]),
            (ar_raw[0], ar_raw[1]),
        )
    else:
        ranges = grid_ranges

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    adapter = OrigamiAdapter()
    eff_pert_weight = float(bench_cfg.get("perturbation_weight", 0.25)) if perturbation_weight is None else float(perturbation_weight)
    if not math.isfinite(eff_pert_weight) or eff_pert_weight < 0.0:
        raise ValueError(f"perturbation_weight must be finite and >= 0.0, got {eff_pert_weight!r}")
    eff_pert_weight = min(1.0, eff_pert_weight)
    eff_use_surrogate = bool(surr_cfg.get("enabled", True)) if use_surrogate is None else bool(use_surrogate)
    benchmark = DeterministicFlightBenchmark(
        duration_s=float(bench_cfg.get("duration_s", 6.0)),
        dt=float(bench_cfg.get("dt", 0.002)),
        device=device,
        perturbation_weight=eff_pert_weight,
    )
    archive = MAPElitesGridArchive(bins=bins, ranges=ranges)
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=benchmark,
        adapter=adapter,
        seed=seed,
        use_surrogate=eff_use_surrogate,
        surrogate_oversample=int(surr_cfg.get("oversample", 3)),
        surrogate_ucb_kappa=float(surr_cfg.get("ucb_kappa", 0.5)),
        surrogate_min_samples=int(surr_cfg.get("min_samples", 12)),
    )

    # Stage 1 & 2: MCTS (or random non-MCTS) bootstrap + 3D MAP-Elites illumination
    if use_mcts and bootstrap_count > 0:
        engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    elif not use_mcts:
        _bootstrap_random_population(engine, count=max(1, bootstrap_count))
    eff_iters = iterations if (use_mcts or engine.archive.cells) else 0
    if eff_iters > 0 and hasattr(engine, 'run_batch_iterations') and batch_size > 1:
        engine.run_batch_iterations(eff_iters, batch_size=batch_size)
    elif eff_iters > 0:
        engine.run_iterations(eff_iters)

    # Stage 2.5 shortlist re-ranking on 12x6 VLM before Stage 3 top-k truncation (prevents rank inversion)
    all_elites = sorted(
        archive.get_elites(),
        key=lambda c: c.benchmark.composite_score if c.benchmark else 0.0,
        reverse=True,
    )
    shortlist_n = min(len(all_elites), max(top_k * 3, 8))
    shortlist = [copy.deepcopy(e) for e in all_elites[:shortlist_n]]
    for cand in shortlist:
        if cand.metadata.get("vlm_polar", {}).get("high_fidelity_lattice") != "12x6":
            cand.benchmark = benchmark.evaluate_high_fidelity(cand, n_span=12, n_chord=6)
    valid_shortlist = [c for c in shortlist if c.benchmark is not None and c.benchmark.valid]
    if valid_shortlist:
        shortlist = valid_shortlist
    shortlist.sort(
        key=lambda c: c.benchmark.composite_score if (c.benchmark and c.benchmark.valid) else 0.0,
        reverse=True,
    )
    elites = shortlist[:top_k]
    elevon_bounds = tuple(float(x) for x in trim_cfg.get("elevon_bounds", [-4.0, 8.0]))
    dihedral_bounds = tuple(float(x) for x in trim_cfg.get("dihedral_bounds", [0.0, 8.0]))
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=benchmark,
        max_iter=trim_iterations,
        elevon_bounds=(elevon_bounds[0], elevon_bounds[1]),
        dihedral_bounds=(dihedral_bounds[0], dihedral_bounds[1]),
        high_fidelity=True,
        n_span=12,
        n_chord=6,
    )
    evaluator = RobustnessEvaluator(benchmark=benchmark, n_span=12, n_chord=6)

    exported: list[Dict[str, Any]] = []
    for elite in elites:
        if use_trim and trim_iterations > 0:
            trimmer.optimize_trim(elite)
        if elite.metadata.get("vlm_polar", {}).get("high_fidelity_lattice") != "12x6":
            elite.benchmark = benchmark.evaluate_high_fidelity(elite)
        rob = evaluator.evaluate(elite, seed=seed)
        entry: Dict[str, Any] = {
            "candidate_id": elite.candidate_id,
            "composite_score": elite.benchmark.composite_score if elite.benchmark else 0.0,
            "robustness_score": rob.overall_robustness_score,
            "descriptor": asdict(elite.descriptor) if elite.descriptor else {},
            "vlm_polar": dict(elite.metadata.get("vlm_polar", {})),
            "config": asdict(elite.config),
            "geometry": elite.geometry.to_dict() if elite.geometry else {},
            "benchmark": elite.benchmark.to_dict() if elite.benchmark else {},
            "metadata": {
                "vlm_polar": dict(elite.metadata.get("vlm_polar", {})),
                "robustness_report": rob.to_dict(),
                "macro_steps": list(elite.metadata.get("macro_steps", [])),
            },
        }
        exported.append(entry)

    # Re-sort descending after trim optimization so rank order matches final composite_score
    exported.sort(key=lambda e: (float(e.get("composite_score", 0.0)), float(e.get("robustness_score", 0.0))), reverse=True)

    # Export individual elite_rank{i}_{cid}.json files for tools/view_milcy_elite.py compatibility
    for rank, entry in enumerate(exported, start=1):
        cid = entry["candidate_id"]
        (out / f"elite_rank{rank}_{cid}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    archive_elites = archive.get_elites()
    qd_score = float(sum(max(0.0, float(c.benchmark.composite_score)) for c in archive_elites if c.benchmark is not None and math.isfinite(float(c.benchmark.composite_score))))
    summary = {
        "seed": seed,
        "backend": benchmark.sim.backend.name,
        "iterations": iterations,
        "archive_elites": len(archive_elites),
        "coverage": archive.coverage(),
        "qd_score": qd_score,
        "total_evaluations": int(archive.total_evaluations),
        "rejected_evaluations": int(archive.rejected_evaluations),
        "config_snapshot": {
            "use_surrogate": eff_use_surrogate,
            "use_mcts": bool(use_mcts),
            "use_trim": bool(use_trim) and trim_iterations > 0,
            "perturbation_weight": float(benchmark.perturbation_weight),
            "grid_bins": list(bins),
            "grid_ranges": [list(r) for r in ranges],
            "batch_size": int(batch_size),
            "bootstrap_count": int(bootstrap_count) if use_mcts else max(1, int(bootstrap_count)),
            "mcts_iterations": int(mcts_iterations) if use_mcts else 0,
            "trim_iterations": int(trim_iterations) if use_trim else 0,
            "cfd_calibration_version": str(getattr(benchmark.vlm.calibration, "version", "")),
        },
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
    parser.add_argument("--no-surrogate", action="store_true", help="Disable SAIL RBF surrogate pre-screening")
    parser.add_argument("--no-mcts", action="store_true", help="Disable Stage 1 MCTS skeleton bootstrap")
    parser.add_argument("--no-trim", action="store_true", help="Disable Stage 3 Nelder-Mead trim optimization")
    parser.add_argument("--perturbation-weight", type=float, default=None, help="Override launch/aero perturbation weight")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.iterations < 0:
        parser.error(f"--iterations must be >= 0, got {args.iterations}")
    if args.bootstrap_count < 0:
        parser.error(f"--bootstrap-count must be >= 0, got {args.bootstrap_count}")
    if args.perturbation_weight is not None and (not math.isfinite(args.perturbation_weight) or not (0.0 <= args.perturbation_weight <= 1.0)):
        parser.error(f"--perturbation-weight must be finite and in [0.0, 1.0], got {args.perturbation_weight}")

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
        use_surrogate=False if args.no_surrogate else None,
        perturbation_weight=args.perturbation_weight,
        use_mcts=not args.no_mcts,
        use_trim=not args.no_trim,
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
