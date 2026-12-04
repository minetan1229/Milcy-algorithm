#!/usr/bin/env python3
"""Reproducible multi-seed ablation & baseline benchmark suite for academic evaluation.

Runs controlled multi-seed comparisons across:
  - full_milcy:        MAP-Elites + SAIL RBF/GP surrogate + perturbation worst-case gate
  - no_surrogate:      MAP-Elites without SAIL surrogate pre-screening
  - no_perturbation:   MAP-Elites without Stage 2 worst-case perturbation gate (perturbation_weight=0)
  - random_search:     Uniform random parametric mutations with identical evaluation budget
Plus fixed reference hand-designed baselines (standard dart, balanced glider, wide-wing glider).

Outputs JSON and Markdown summary tables with mean, std, median, IQR, and Mann-Whitney U
p-values (via scipy.stats) comparing each ablation/baseline against `full_milcy`.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive
from milcy.search.mutation import mutate_parametric_config


def reference_hand_designs() -> Dict[str, ParametricOrigamiConfig]:
    """Return reproducible hand-designed reference paper-airplane baselines."""
    return {
        "ref_classic_dart": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=1.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.07),
            wing=ParametricWingSpec(wingspan_ratio=0.62, dihedral_deg=2.5, elevon_left_deg=1.5, elevon_right_deg=1.5, has_winglet=False),
        ),
        "ref_balanced_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=1.2),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
        "ref_wide_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.75, nose_length_ratio=0.30, nose_ballast_g=1.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.88, dihedral_deg=5.0, elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
        ),
    }


def _make_archive() -> MAPElitesGridArchive:
    return MAPElitesGridArchive(
        bins=(6, 6, 6),
        ranges=((0.18, 0.34), (0.00, 0.50), (0.75, 1.85)),
    )


def _run_random_search(
    iterations: int,
    seed: int,
    eval_benchmark: DeterministicFlightBenchmark,
) -> Dict[str, float]:
    """Random-search baseline under identical archive and evaluation budget."""
    rng = random.Random(seed)
    adapter = OrigamiAdapter()
    archive = _make_archive()
    base = ParametricOrigamiConfig()
    for idx in range(iterations):
        cfg = mutate_parametric_config(base, mutation_rate=0.85, rng=rng)
        cand = adapter.compile_candidate(cfg, candidate_id=f"rand-{seed}-{idx:04d}")
        ok, _ = validate_tier0(cand)
        if not ok:
            continue
        eval_benchmark.evaluate_candidate(cand)
        archive.add_candidate(cand)
    elites = archive.get_elites()
    best = archive.get_global_best()
    best_score = float(best.benchmark.composite_score) if (best and best.benchmark and best.benchmark.valid) else 0.0
    qd_score = float(sum(e.benchmark.composite_score for e in elites if e.benchmark and e.benchmark.valid))
    return {
        "best_score": best_score,
        "qd_score": qd_score,
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
    }


def _run_variant(
    variant: str,
    iterations: int,
    seed: int,
    bootstrap_count: int,
    mcts_iterations: int,
    batch_size: int,
    eval_benchmark: DeterministicFlightBenchmark,
) -> Dict[str, float]:
    if variant == "random_search":
        return _run_random_search(iterations=iterations + bootstrap_count, seed=seed, eval_benchmark=eval_benchmark)

    use_surrogate = variant != "no_surrogate"
    train_pert = 0.0 if variant == "no_perturbation" else 0.25
    train_bench = DeterministicFlightBenchmark(
        duration_s=eval_benchmark.duration_s,
        dt=eval_benchmark.dt,
        device=eval_benchmark.device,
        perturbation_weight=train_pert,
    )
    archive = _make_archive()
    engine = MAPElitesEngine(
        archive=archive,
        adapter=OrigamiAdapter(),
        benchmark=train_bench,
        seed=seed,
        use_surrogate=use_surrogate,
    )
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    if batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)

    # Re-evaluate all elites on the shared canonical benchmark (perturbation_weight=0.25) for fair comparison
    elites = archive.get_elites()
    if train_pert != eval_benchmark.perturbation_weight and elites:
        eval_benchmark.evaluate_batch(elites)
    scores = [float(e.benchmark.composite_score) for e in elites if e.benchmark and e.benchmark.valid]
    return {
        "best_score": max(scores) if scores else 0.0,
        "qd_score": float(sum(scores)),
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
    }


def _build_provenance(command: Optional[str] = None) -> Dict[str, str]:
    """Capture reproducibility provenance metadata for benchmark JSON outputs."""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        git_commit = "unknown"
    return {
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": command if command is not None else " ".join(sys.argv),
    }


def _summarize_values(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75]) if arr.size > 0 else (0.0, 0.0, 0.0)
    return {
        "mean": float(np.mean(arr)) if arr.size > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
    }


def run_paper_benchmarks(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    iterations: int = 24,
    bootstrap_count: int = 3,
    mcts_iterations: int = 12,
    batch_size: int = 4,
    duration_s: float = 4.0,
    variants: Sequence[str] = ("full_milcy", "no_surrogate", "no_perturbation", "random_search"),
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    """Execute multi-seed ablation & reference baseline benchmark suite."""
    from scipy.stats import mannwhitneyu

    eval_bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    adapter = OrigamiAdapter()

    ref_results: Dict[str, Dict[str, float]] = {}
    for name, cfg in reference_hand_designs().items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        res = eval_bench.evaluate_candidate(cand)
        ref_results[name] = {
            "composite_score": float(res.composite_score) if res.valid else 0.0,
            "low_distance_m": float(res.low_speed.distance_m),
            "mid_distance_m": float(res.mid_speed.distance_m),
            "valid": 1.0 if res.valid else 0.0,
        }

    per_variant_runs: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
    for v in variants:
        for s in seeds:
            run_metrics = _run_variant(
                variant=v,
                iterations=iterations,
                seed=int(s),
                bootstrap_count=bootstrap_count,
                mcts_iterations=mcts_iterations,
                batch_size=batch_size,
                eval_benchmark=eval_bench,
            )
            run_metrics["seed"] = float(s)
            per_variant_runs[v].append(run_metrics)

    summary: Dict[str, Any] = {}
    ref_best = [r["best_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_qd = [r["qd_score"] for r in per_variant_runs.get("full_milcy", [])]
    for v, runs in per_variant_runs.items():
        bests = [r["best_score"] for r in runs]
        qds = [r["qd_score"] for r in runs]
        covs = [r["coverage"] for r in runs]
        entry: Dict[str, Any] = {
            "best_score": _summarize_values(bests),
            "qd_score": _summarize_values(qds),
            "coverage": _summarize_values(covs),
        }
        if v != "full_milcy" and len(ref_best) >= 2 and len(bests) >= 2:
            _, p_best = mannwhitneyu(ref_best, bests, alternative="two-sided")
            _, p_qd = mannwhitneyu(ref_qd, qds, alternative="two-sided")
            entry["mannwhitney_p_vs_full_best"] = float(p_best)
            entry["mannwhitney_p_vs_full_qd"] = float(p_qd)
        summary[v] = entry

    report: Dict[str, Any] = {
        "provenance": _build_provenance(),
        "seeds": [int(s) for s in seeds],
        "iterations": int(iterations),
        "bootstrap_count": int(bootstrap_count),
        "duration_s": float(duration_s),
        "reference_hand_designs": ref_results,
        "summary": summary,
        "runs": per_variant_runs,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "paper_benchmarks.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md_lines = [
            "# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark",
            "",
            f"Seeds: {list(seeds)} | Iterations: {iterations} | Duration: {duration_s}s",
            "",
            "| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Coverage (mean) | p-val vs full (Best) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for v in variants:
            sv = summary[v]
            p_str = f"{sv['mannwhitney_p_vs_full_best']:.4f}" if "mannwhitney_p_vs_full_best" in sv else "-"
            md_lines.append(
                f"| `{v}` | {sv['best_score']['mean']:.3f} +/- {sv['best_score']['std']:.3f} "
                f"| {sv['qd_score']['mean']:.3f} +/- {sv['qd_score']['std']:.3f} "
                f"| {sv['coverage']['mean']:.3f} | {p_str} |"
            )
        (output_dir / "paper_benchmarks.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed ablation & baseline benchmarks for paper reporting")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--bootstrap-count", type=int, default=3)
    parser.add_argument("--mcts-iterations", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=4.0)
    parser.add_argument("--output-dir", type=str, default="output/paper_benchmarks")
    args = parser.parse_args()
    seed_list = [int(tok.strip()) for tok in args.seeds.split(",") if tok.strip()]
    rep = run_paper_benchmarks(
        seeds=seed_list,
        iterations=args.iterations,
        bootstrap_count=args.bootstrap_count,
        mcts_iterations=args.mcts_iterations,
        batch_size=args.batch_size,
        duration_s=args.duration_s,
        output_dir=Path(args.output_dir),
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
