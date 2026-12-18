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
    target_n, seeded, max_attempts = max(1, int(count)), 0, max(max(1, int(count)) * 3, 6)
    for idx in range(max_attempts + 1):
        if seeded >= target_n or (idx == max_attempts and engine.archive.cells):
            break
        strict_v2 = bool(getattr(engine.adapter, "strict_v2", False))
        allow_gusset = bool(getattr(engine.adapter, "allow_4valent_gusset", False))
        cfg = ParametricOrigamiConfig() if (idx == max_attempts and not strict_v2) else mutate_parametric_config(ParametricOrigamiConfig(), mutation_rate=1.0, rng=engine.rng, strict_v2=strict_v2, allow_4valent_gusset=allow_gusset)
        cand = engine.adapter.compile_candidate(cfg, candidate_id=f"rand-seed-{idx:03d}", include_macro=True)
        if not validate_tier0(cand)[0]:
            engine.surrogate.observe(cand.config, 0.0, feasible=False)
            continue
        b = engine.benchmark.evaluate_candidate(cand)
        engine.surrogate.observe(cand.config, b.composite_score if b.valid else 0.0, feasible=bool(b.valid))
        engine.archive.add_candidate(cand)
        if cand.descriptor is not None and b.valid:
            engine._update_island(seeded % engine.num_islands, cand)
            seeded += 1


def _resolve_grid_settings(
    me_cfg: Dict[str, Any],
    grid_bins: Optional[Tuple[int, int, int]],
    grid_ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
) -> Tuple[Tuple[int, int, int], Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    if grid_bins is not None:
        bins = grid_bins
    else:
        raw_bins = [int(x) for x in me_cfg.get("bins", [6, 6, 6])]
        bins = (raw_bins[0], raw_bins[1], raw_bins[2])
    if grid_ranges is not None:
        return bins, grid_ranges
    wl_raw = [float(x) for x in me_cfg.get("wing_loading_range", [0.14, 0.24])]
    st_raw = [float(x) for x in me_cfg.get("stability_range", [0.00, 0.30])]
    ar_raw = [float(x) for x in me_cfg.get("aspect_ratio_range", [0.62, 1.25])]
    ranges = (
        (wl_raw[0], wl_raw[1]),
        (st_raw[0], st_raw[1]),
        (ar_raw[0], ar_raw[1]),
    )
    return bins, ranges


def _shortlist_and_rerank(
    archive: MAPElitesGridArchive,
    benchmark: DeterministicFlightBenchmark,
    top_k: int,
) -> list[Any]:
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
    shortlist = [c for c in shortlist if c.benchmark is not None and c.benchmark.valid]
    shortlist.sort(
        key=lambda c: c.benchmark.composite_score if (c.benchmark and c.benchmark.valid) else 0.0,
        reverse=True,
    )
    return shortlist[:top_k]


def _trim_and_export_elites(
    elites: list[Any],
    adapter: OrigamiAdapter,
    benchmark: DeterministicFlightBenchmark,
    trim_cfg: Dict[str, Any],
    trim_iterations: int,
    use_trim: bool,
    seed: int,
    out: Path,
) -> list[Dict[str, Any]]:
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

    exported.sort(key=lambda e: (float(e.get("composite_score", 0.0)), float(e.get("robustness_score", 0.0))), reverse=True)
    for rank, entry in enumerate(exported, start=1):
        cid = entry["candidate_id"]
        (out / f"elite_rank{rank}_{cid}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return exported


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
    strict_v2: bool = True,
    allow_4valent_gusset: bool = True,
) -> Dict[str, Any]:
    """Execute the full 4-stage Milcy morphogenetic QD pipeline."""
    cfg = _load_yaml_config(config_path)
    me_cfg = cfg.get("map_elites", {})
    bench_cfg = cfg.get("benchmark", {})
    trim_cfg = cfg.get("trim", {})
    surr_cfg = cfg.get("surrogate", {})

    bins, ranges = _resolve_grid_settings(me_cfg, grid_bins, grid_ranges)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    adapter = OrigamiAdapter(strict_v2=bool(strict_v2), allow_4valent_gusset=bool(allow_4valent_gusset))
    eff_pert_weight = float(bench_cfg.get("perturbation_weight", 0.25)) if perturbation_weight is None else float(perturbation_weight)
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

    if use_mcts and bootstrap_count > 0:
        engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    elif not use_mcts:
        _bootstrap_random_population(engine, count=max(1, bootstrap_count))
    eff_iters = iterations if (use_mcts or engine.archive.cells) else 0
    if eff_iters > 0 and hasattr(engine, "run_batch_iterations") and batch_size > 1:
        engine.run_batch_iterations(eff_iters, batch_size=batch_size)
    elif eff_iters > 0:
        engine.run_iterations(eff_iters)

    elites = _shortlist_and_rerank(archive, benchmark, top_k)
    exported = _trim_and_export_elites(elites, adapter, benchmark, trim_cfg, trim_iterations, use_trim, seed, out)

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
            "strict_v2": bool(strict_v2),
            "allow_4valent_gusset": bool(allow_4valent_gusset),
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
    parser.add_argument("--strict-v2", action="store_true", default=True, help="Enforce strict_v2 physical hand-foldability Tier-0 constraints (default: enabled)")
    parser.add_argument("--no-strict-v2", dest="strict_v2", action="store_false", help="Disable strict_v2 physical hand-foldability Tier-0 constraints (legacy mode)")
    parser.add_argument("--allow-4valent-gusset", action="store_true", default=True, help="Allow SO(3)-verified non-sliver 4-valent winglet-elevon gussets under strict_v2 (default: enabled)")
    parser.add_argument("--no-4valent-gusset", dest="allow_4valent_gusset", action="store_false", help="Disallow 4-valent winglet-elevon gussets under strict_v2")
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
        use_surrogate=False if args.no_surrogate else None,
        perturbation_weight=args.perturbation_weight,
        use_mcts=not args.no_mcts,
        use_trim=not args.no_trim,
        strict_v2=bool(args.strict_v2),
        allow_4valent_gusset=bool(args.allow_4valent_gusset),
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
