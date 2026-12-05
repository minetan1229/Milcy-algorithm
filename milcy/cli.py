"""Milcy-algorithm headless CUI entry point (MCTS -> VLM+6DoF MAP-Elites -> Trim -> Robustness)."""

from __future__ import annotations

import argparse
import copy
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import PAPER_MODE_CLIP_BALLAST, VALID_PAPER_MODES, PaperMode
from milcy.eval.robustness import RobustnessEvaluator
from milcy.origami.adapter import OrigamiAdapter
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "milcy_map_elites.yaml"


def collect_provenance(wall_time_s: float) -> Dict[str, Any]:
    """Collect reproducible runtime provenance metadata (git SHA, library versions, wall time)."""
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_sha = "unknown"
    try:
        import numpy as np

        numpy_ver = str(np.__version__)
    except ImportError:
        numpy_ver = "unavailable"
    try:
        import scipy

        scipy_ver = str(scipy.__version__)
    except ImportError:
        scipy_ver = "unavailable"
    return {
        "git_commit_sha": git_sha,
        "python_version": platform.python_version(),
        "numpy_version": numpy_ver,
        "scipy_version": scipy_ver,
        "wall_time_s": round(float(wall_time_s), 4),
    }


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
    paper_mode: Optional[PaperMode] = None,
) -> Dict[str, Any]:
    """Execute the full 4-stage Milcy morphogenetic QD pipeline."""
    t_start = time.perf_counter()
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
        wl_raw = [float(x) for x in me_cfg.get("wing_loading_range", [0.18, 0.34])]
        st_raw = [float(x) for x in me_cfg.get("stability_range", [0.10, 0.65])]
        ar_raw = [float(x) for x in me_cfg.get("aspect_ratio_range", [0.75, 1.85])]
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
    benchmark = DeterministicFlightBenchmark(
        duration_s=float(bench_cfg.get("duration_s", 6.0)),
        dt=float(bench_cfg.get("dt", 0.002)),
        device=device,
        perturbation_weight=float(bench_cfg.get("perturbation_weight", 0.25)),
    )
    archive = MAPElitesGridArchive(bins=bins, ranges=ranges)
    raw_mode = paper_mode if paper_mode is not None else str(cfg.get("paper_mode", PAPER_MODE_CLIP_BALLAST))
    if raw_mode not in VALID_PAPER_MODES:
        raise ValueError(f"Unsupported paper_mode {raw_mode!r}; expected one of {VALID_PAPER_MODES}")
    resolved_paper_mode: PaperMode = raw_mode  # type: ignore[assignment]
    engine = MAPElitesEngine(
        archive=archive,
        benchmark=benchmark,
        adapter=adapter,
        seed=seed,
        use_surrogate=bool(surr_cfg.get("enabled", True)) if use_surrogate is None else bool(use_surrogate),
        surrogate_oversample=int(surr_cfg.get("oversample", 3)),
        surrogate_ucb_kappa=float(surr_cfg.get("ucb_kappa", 0.5)),
        surrogate_min_samples=int(surr_cfg.get("min_samples", 12)),
        paper_mode=resolved_paper_mode,
    )

    # Stage 1 & 2: MCTS bootstrap + 3D MAP-Elites illumination (VLM + lightweight 6DoF)
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    if hasattr(engine, 'run_batch_iterations') and batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)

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

    # Re-sort descending after trim optimization; gate out collapsed elites (robustness_score <= 0.0)
    # so a structurally failed candidate can never take Rank 1 ahead of a surviving elite.
    exported.sort(
        key=lambda e: (
            1 if float(e.get("robustness_score", 0.0)) > 0.0 else 0,
            float(e.get("composite_score", 0.0)),
            float(e.get("robustness_score", 0.0)),
        ),
        reverse=True,
    )

    # Export individual elite_rank{i}_{cid}.json files for tools/view_milcy_elite.py compatibility
    for rank, entry in enumerate(exported, start=1):
        cid = entry["candidate_id"]
        (out / f"elite_rank{rank}_{cid}.json").write_text(
            json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary = {
        "seed": seed,
        "paper_mode": resolved_paper_mode,
        "backend": benchmark.sim.backend.name,
        "iterations": iterations,
        "archive_elites": len(archive.get_elites()),
        "coverage": archive.coverage(),
        "provenance": collect_provenance(time.perf_counter() - t_start),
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
    parser.add_argument(
        "--paper-mode",
        type=str,
        default=None,
        choices=list(VALID_PAPER_MODES),
        help="Paper/ballast mode: clip_ballast (default) or pure_a4_80gsm (unballasted 80gsm A4)",
    )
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
        paper_mode=args.paper_mode,
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
