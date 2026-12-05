#!/usr/bin/env python3
"""Reproducible multi-seed ablation & baseline benchmark suite for academic evaluation.

Runs controlled multi-seed comparisons across:
  - full_milcy:        MAP-Elites + SAIL RBF/GP surrogate + perturbation worst-case gate
  - no_surrogate:      MAP-Elites without SAIL surrogate pre-screening
  - no_perturbation:   MAP-Elites without Stage 2 worst-case perturbation gate (perturbation_weight=0)
  - random_search:     Uniform random parametric mutations with identical initial seeds & evaluation budget
Plus fixed reference hand-designed baselines (standard dart, balanced glider, wide-wing glider).

Reads `config/milcy_map_elites.yaml` as the single source of truth (SSOT) for archive
grid bounds, benchmark duration, dt, and perturbation weight.
Outputs JSON and Markdown summary tables with mean, std, median, IQR, Mann-Whitney U
p-values (Best & QD via scipy.stats), all 3 reference baselines, and runtime provenance.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import _load_yaml_config, collect_provenance
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.origami.mcts import MCTSOrigamiGenerator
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


def _resolve_ssot_settings(
    config_path: Optional[str] = None,
    duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Load archive & benchmark SSOT parameters from config/milcy_map_elites.yaml."""
    cfg = _load_yaml_config(config_path)
    me_cfg = cfg.get("map_elites", {})
    bench_cfg = cfg.get("benchmark", {})
    surr_cfg = cfg.get("surrogate", {})

    raw_bins = [int(x) for x in me_cfg.get("bins", [6, 6, 6])]
    bins: Tuple[int, int, int] = (raw_bins[0], raw_bins[1], raw_bins[2])
    wl_raw = [float(x) for x in me_cfg.get("wing_loading_range", [0.18, 0.34])]
    st_raw = [float(x) for x in me_cfg.get("stability_range", [0.10, 0.65])]
    ar_raw = [float(x) for x in me_cfg.get("aspect_ratio_range", [0.75, 1.85])]
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (wl_raw[0], wl_raw[1]),
        (st_raw[0], st_raw[1]),
        (ar_raw[0], ar_raw[1]),
    )
    resolved_duration = float(bench_cfg.get("duration_s", 6.0)) if duration_s is None else float(duration_s)
    return {
        "bins": bins,
        "ranges": ranges,
        "duration_s": resolved_duration,
        "dt": float(bench_cfg.get("dt", 0.002)),
        "perturbation_weight": float(bench_cfg.get("perturbation_weight", 0.25)),
        "surrogate_oversample": int(surr_cfg.get("oversample", 3)),
        "surrogate_ucb_kappa": float(surr_cfg.get("ucb_kappa", 0.5)),
        "surrogate_min_samples": int(surr_cfg.get("min_samples", 12)),
    }


def _make_archive(
    bins: Optional[Tuple[int, int, int]] = None,
    ranges: Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = None,
) -> MAPElitesGridArchive:
    if bins is None or ranges is None:
        ssot = _resolve_ssot_settings()
        bins = ssot["bins"] if bins is None else bins
        ranges = ssot["ranges"] if ranges is None else ranges
    return MAPElitesGridArchive(bins=bins, ranges=ranges)


def _run_random_search(
    iterations: int,
    seed: int,
    bootstrap_count: int,
    mcts_iterations: int,
    eval_benchmark: DeterministicFlightBenchmark,
    bins: Tuple[int, int, int],
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
) -> Dict[str, float]:
    """Random-search baseline with identical initial bootstrap seeds, archive, and evaluation budget."""
    rng = random.Random(seed)
    adapter = OrigamiAdapter()
    archive = _make_archive(bins=bins, ranges=ranges)

    # Identical initial seed bootstrap as MAPElitesEngine.bootstrap_population
    mcts = MCTSOrigamiGenerator(adapter=adapter, seed=rng.randint(1, 100000))
    init_seeds = mcts.search_valid_candidates(iterations=mcts_iterations, top_k=bootstrap_count)
    for idx, raw_seed in enumerate(init_seeds):
        cand = adapter.compile_candidate(
            raw_seed.config,
            candidate_id=f"rand-seed-{seed}-{idx:03d}",
            include_macro=True,
        )
        ok, _ = validate_tier0(cand)
        if ok:
            eval_benchmark.evaluate_candidate(cand)
            archive.add_candidate(cand)

    has_stable_seed = any(
        (c.descriptor is not None and c.descriptor.static_stability > 0.05)
        for _, c in archive.cells.values()
    )
    if not has_stable_seed:
        stable_cfg = ParametricOrigamiConfig(
            nose=ParametricNoseSpec(
                fold_count=4,
                taper_ratio=0.58,
                nose_length_ratio=0.31,
                nose_ballast_g=1.3,
            ),
            keel=ParametricKeelSpec(keel_depth_ratio=0.075),
            wing=ParametricWingSpec(
                wingspan_ratio=0.72,
                dihedral_deg=4.0,
                elevon_left_deg=2.5,
                elevon_right_deg=2.5,
                has_winglet=True,
                winglet_angle_deg=45.0,
            ),
        )
        stable_cand = adapter.compile_candidate(
            stable_cfg,
            candidate_id=f"rand-stable-seed-{seed}",
            include_macro=True,
        )
        ok, _ = validate_tier0(stable_cand)
        if ok:
            eval_benchmark.evaluate_candidate(stable_cand)
            archive.add_candidate(stable_cand)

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
    ssot: Dict[str, Any],
) -> Dict[str, float]:
    bins: Tuple[int, int, int] = ssot["bins"]
    ranges: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ssot["ranges"]
    if variant == "random_search":
        return _run_random_search(
            iterations=iterations,
            seed=seed,
            bootstrap_count=bootstrap_count,
            mcts_iterations=mcts_iterations,
            eval_benchmark=eval_benchmark,
            bins=bins,
            ranges=ranges,
        )

    use_surrogate = variant != "no_surrogate"
    train_pert = 0.0 if variant == "no_perturbation" else float(ssot["perturbation_weight"])
    train_bench = DeterministicFlightBenchmark(
        duration_s=eval_benchmark.duration_s,
        dt=eval_benchmark.dt,
        device=eval_benchmark.device,
        perturbation_weight=train_pert,
    )
    archive = _make_archive(bins=bins, ranges=ranges)
    engine = MAPElitesEngine(
        archive=archive,
        adapter=OrigamiAdapter(),
        benchmark=train_bench,
        seed=seed,
        use_surrogate=use_surrogate,
        surrogate_oversample=int(ssot["surrogate_oversample"]),
        surrogate_ucb_kappa=float(ssot["surrogate_ucb_kappa"]),
        surrogate_min_samples=int(ssot["surrogate_min_samples"]),
    )
    engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    if batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)

    # Re-evaluate all elites on the shared canonical benchmark for fair comparison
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



def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Cliff's delta nonparametric effect size in [-1, 1] (positive => x > y)."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0
    greater = 0
    less = 0
    for xi in x:
        xf = float(xi)
        for yj in y:
            yf = float(yj)
            if xf > yf:
                greater += 1
            elif xf < yf:
                less += 1
    return float((greater - less) / (nx * ny))


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison correction to p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, max(0.0, (m - rank) * p_val))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_mean_ci(
    vals: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute deterministic percentile bootstrap confidence interval for the sample mean."""
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0)
    if arr.size == 1:
        v = float(arr[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (0.5 * alpha)))
    hi = float(np.percentile(means, 100.0 * (1.0 - 0.5 * alpha)))
    return (lo, hi)


def wilcoxon_signed_rank_p(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute paired two-sided Wilcoxon signed-rank p-value (returns 1.0 if all diffs are 0)."""
    from scipy.stats import wilcoxon

    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if ax.size < 2 or ax.size != ay.size:
        return 1.0
    diff = ax - ay
    if np.all(np.abs(diff) <= 1.0e-15):
        return 1.0
    try:
        _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(p_val)
    except ValueError:
        return 1.0


def _summarize_values(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75]) if arr.size > 0 else (0.0, 0.0, 0.0)
    ci_lo, ci_hi = bootstrap_mean_ci(vals)
    return {
        "mean": float(np.mean(arr)) if arr.size > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }


def run_paper_benchmarks(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    iterations: int = 24,
    bootstrap_count: int = 3,
    mcts_iterations: int = 12,
    batch_size: int = 4,
    duration_s: Optional[float] = None,
    variants: Sequence[str] = ("full_milcy", "no_surrogate", "no_perturbation", "random_search"),
    output_dir: Path | None = None,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute multi-seed ablation & reference baseline benchmark suite."""
    from scipy.stats import mannwhitneyu

    t_start = time.perf_counter()
    ssot = _resolve_ssot_settings(config_path=config_path, duration_s=duration_s)
    resolved_duration = float(ssot["duration_s"])
    eval_bench = DeterministicFlightBenchmark(
        duration_s=resolved_duration,
        dt=float(ssot["dt"]),
        device="cpu",
        perturbation_weight=float(ssot["perturbation_weight"]),
    )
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
                ssot=ssot,
            )
            run_metrics["seed"] = float(s)
            per_variant_runs[v].append(run_metrics)

    summary: Dict[str, Any] = {}
    ref_best = [r["best_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_qd = [r["qd_score"] for r in per_variant_runs.get("full_milcy", [])]
    comp_variants: List[str] = []
    raw_p_best: List[float] = []
    raw_p_qd: List[float] = []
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
            entry["wilcoxon_p_vs_full_best"] = wilcoxon_signed_rank_p(ref_best, bests)
            entry["wilcoxon_p_vs_full_qd"] = wilcoxon_signed_rank_p(ref_qd, qds)
            entry["cliffs_delta_vs_full_best"] = cliffs_delta(ref_best, bests)
            entry["cliffs_delta_vs_full_qd"] = cliffs_delta(ref_qd, qds)
            comp_variants.append(v)
            raw_p_best.append(float(p_best))
            raw_p_qd.append(float(p_qd))
        summary[v] = entry

    if comp_variants:
        adj_best = holm_bonferroni_adjust(raw_p_best)
        adj_qd = holm_bonferroni_adjust(raw_p_qd)
        for v_c, hb, hq in zip(comp_variants, adj_best, adj_qd):
            summary[v_c]["holm_p_vs_full_best"] = float(hb)
            summary[v_c]["holm_p_vs_full_qd"] = float(hq)

    provenance = collect_provenance(time.perf_counter() - t_start)
    report: Dict[str, Any] = {
        "seeds": [int(s) for s in seeds],
        "iterations": int(iterations),
        "bootstrap_count": int(bootstrap_count),
        "mcts_iterations": int(mcts_iterations),
        "duration_s": resolved_duration,
        "config_ssot": {
            "bins": list(ssot["bins"]),
            "ranges": [list(r) for r in ssot["ranges"]],
            "dt": float(ssot["dt"]),
            "perturbation_weight": float(ssot["perturbation_weight"]),
        },
        "provenance": provenance,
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
            f"Seeds: {list(seeds)} | Iterations: {iterations} | Bootstrap: {bootstrap_count} | Duration: {resolved_duration}s",
            f"Provenance: git=`{provenance['git_commit_sha'][:12]}` | Python {provenance['python_version']} | NumPy {provenance['numpy_version']} | SciPy {provenance['scipy_version']} | Wall: {provenance['wall_time_s']:.2f}s",
            "",
            "## Ablation & Search Baselines",
            "",
            "| Variant | Best (mean +/- std) | Best (median / IQR) | QD (mean +/- std) | QD (median / IQR) | Coverage (mean) | p-val Best (Holm) | p-val QD (Holm) | Cliff's d (Best / QD) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for v in variants:
            sv = summary[v]
            if "mannwhitney_p_vs_full_best" in sv:
                pb_str = f"{sv['mannwhitney_p_vs_full_best']:.4f} ({sv['holm_p_vs_full_best']:.4f})"
                pq_str = f"{sv['mannwhitney_p_vs_full_qd']:.4f} ({sv['holm_p_vs_full_qd']:.4f})"
                cd_str = f"{sv['cliffs_delta_vs_full_best']:+.2f} / {sv['cliffs_delta_vs_full_qd']:+.2f}"
            else:
                pb_str = "-"
                pq_str = "-"
                cd_str = "-"
            md_lines.append(
                f"| `{v}` | {sv['best_score']['mean']:.3f} +/- {sv['best_score']['std']:.3f} "
                f"| {sv['best_score']['median']:.3f} / {sv['best_score']['iqr']:.3f} "
                f"| {sv['qd_score']['mean']:.3f} +/- {sv['qd_score']['std']:.3f} "
                f"| {sv['qd_score']['median']:.3f} / {sv['qd_score']['iqr']:.3f} "
                f"| {sv['coverage']['mean']:.3f} | {pb_str} | {pq_str} | {cd_str} |"
            )
        md_lines.extend(
            [
                "",
                "## Reference Hand-Designed Baselines",
                "",
                "| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Valid |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, rr in ref_results.items():
            md_lines.append(
                f"| `{name}` | {rr['composite_score']:.3f} | {rr['low_distance_m']:.2f} | {rr['mid_distance_m']:.2f} | {rr['valid']:.0f} |"
            )
        (output_dir / "paper_benchmarks.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed ablation & baseline benchmarks for paper reporting")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config SSOT (default: config/milcy_map_elites.yaml)")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46,47,48,49,50,51")
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--bootstrap-count", type=int, default=3)
    parser.add_argument("--mcts-iterations", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--duration-s", type=float, default=None, help="Override benchmark duration_s from YAML SSOT")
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
        config_path=args.config,
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
