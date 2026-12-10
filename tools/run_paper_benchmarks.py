#!/usr/bin/env python3
"""Reproducible multi-seed ablation & baseline benchmark suite for academic evaluation.

Runs controlled multi-seed comparisons across:
  - full_milcy:        MAP-Elites + SAIL RBF/GP surrogate + perturbation worst-case gate + MCTS bootstrap
  - no_surrogate:      MAP-Elites without SAIL surrogate pre-screening
  - no_perturbation:   MAP-Elites without Stage 2 worst-case perturbation gate (perturbation_weight=0)
  - no_mcts:           MAP-Elites without MCTS bootstrap (mcts_iterations=0)
  - random_search:     Uniform random parametric mutations with explicit evaluation-count reporting
Plus fixed reference hand-designed baselines (standard dart, balanced glider, wide-wing glider).

Outputs JSON and Markdown summary tables with provenance metadata, exact physical evaluation
counts, Stage 4 RobustnessEvaluator scores, mean, std, median, IQR, and Mann-Whitney U
p-values (via scipy.stats) comparing each ablation/baseline against `full_milcy`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.cli import _bootstrap_random_population
from milcy.cfd.calibration import load_calibration_profile
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.engine import MAPElitesEngine
from milcy.search.grid import MAPElitesGridArchive


def _load_archive_ssot() -> tuple[tuple[int, int, int], tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
    cfg_path = Path(_REPO_ROOT) / "config" / "milcy_map_elites.yaml"
    if cfg_path.exists():
        import yaml

        me = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("map_elites", {})
        b = [int(x) for x in me.get("bins", [6, 6, 6])]
        wl = [float(x) for x in me.get("wing_loading_range", [0.14, 0.24])]
        st = [float(x) for x in me.get("stability_range", [0.02, 0.28])]
        ar = [float(x) for x in me.get("aspect_ratio_range", [0.62, 1.25])]
        return (b[0], b[1], b[2]), ((wl[0], wl[1]), (st[0], st[1]), (ar[0], ar[1]))
    default_grid = MAPElitesGridArchive()
    return default_grid.bins, default_grid.ranges


ARCHIVE_BINS, ARCHIVE_RANGES = _load_archive_ssot()


def reference_hand_designs() -> Dict[str, ParametricOrigamiConfig]:
    """Return reproducible, Tier-0-valid pure A4 80gsm no-ballast hand-designed reference baselines."""
    return {
        "ref_classic_dart": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.09),
            wing=ParametricWingSpec(
                wingspan_ratio=0.55,
                dihedral_deg=4.0,
                elevon_left_deg=1.0,
                elevon_right_deg=1.0,
                winglet_angle_deg=45.0,
                has_winglet=True,
            ),
            paper_gsm=80.0,
        ),
        "ref_balanced_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(
                wingspan_ratio=0.62,
                dihedral_deg=3.5,
                elevon_left_deg=1.5,
                elevon_right_deg=1.5,
                winglet_angle_deg=45.0,
                has_winglet=True,
            ),
            paper_gsm=80.0,
        ),
        "ref_wide_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=5, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.07),
            wing=ParametricWingSpec(
                wingspan_ratio=0.56,
                dihedral_deg=4.5,
                elevon_left_deg=1.0,
                elevon_right_deg=1.0,
                winglet_angle_deg=55.0,
                has_winglet=True,
            ),
            paper_gsm=80.0,
        ),
    }


def _make_archive() -> MAPElitesGridArchive:
    return MAPElitesGridArchive(bins=ARCHIVE_BINS, ranges=ARCHIVE_RANGES)


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class _CountingBenchmarkProxy:
    """Thin proxy counting exact physical benchmark evaluations without altering physics."""

    def __init__(self, inner: DeterministicFlightBenchmark) -> None:
        self._inner = inner
        self.eval_count: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def evaluate_candidate(self, candidate: Any) -> Any:
        self.eval_count += 1
        return self._inner.evaluate_candidate(candidate)

    def evaluate_batch(self, candidates: Sequence[Any]) -> Any:
        self.eval_count += len(candidates)
        return self._inner.evaluate_batch(candidates)


def _evaluate_top_robustness(
    best_candidate: Any,
    robustness_eval: RobustnessEvaluator,
    seed: int,
) -> float:
    if best_candidate is None or best_candidate.benchmark is None or not best_candidate.benchmark.valid:
        return 0.0
    rep = robustness_eval.evaluate(best_candidate, seed=seed)
    return float(rep.overall_robustness_score)


def _sample_uniform_random_config(rng: random.Random) -> ParametricOrigamiConfig:
    """Sample uniformly across the declared parametric origami search box (pure A4 80gsm, 0g ballast)."""
    elevon_l = rng.uniform(-4.0, 8.0)
    elevon_r = (
        elevon_l
        if (rng.random() > 0.15)
        else max(-4.0, min(8.0, elevon_l + rng.gauss(0.0, 0.3)))
    )
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=rng.randint(3, 5),
            taper_ratio=rng.uniform(0.45, 0.85),
            nose_length_ratio=rng.uniform(0.22, 0.42),
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(
            keel_depth_ratio=rng.uniform(0.06, 0.14),
        ),
        wing=ParametricWingSpec(
            wingspan_ratio=rng.uniform(0.55, 0.88),
            dihedral_deg=rng.uniform(0.0, 8.0),
            elevon_left_deg=elevon_l,
            elevon_right_deg=elevon_r,
            winglet_angle_deg=rng.uniform(15.0, 80.0),
            has_winglet=(rng.random() < 0.5),
        ),
        paper_gsm=80.0,
        grain_angle_deg=0.0,
    )


def _sample_uniform_config(rng: random.Random) -> ParametricOrigamiConfig:
    """Sample uniformly across the full legal pure-A4 80gsm parameter space."""
    elevon = rng.uniform(-4.0, 8.0)
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=rng.randint(3, 6),
            taper_ratio=rng.uniform(0.45, 0.85),
            nose_length_ratio=rng.uniform(0.20, 0.40),
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(keel_depth_ratio=rng.uniform(0.05, 0.14)),
        wing=ParametricWingSpec(
            wingspan_ratio=rng.uniform(0.42, 0.90),
            dihedral_deg=rng.uniform(0.0, 8.0),
            elevon_left_deg=elevon,
            elevon_right_deg=elevon,
            winglet_angle_deg=rng.uniform(20.0, 80.0),
            has_winglet=rng.random() < 0.75,
        ),
        paper_gsm=80.0,
        grain_angle_deg=0.0,
    )


def _run_random_search(
    iterations: int,
    seed: int,
    eval_benchmark: DeterministicFlightBenchmark,
    robustness_eval: RobustnessEvaluator,
) -> Dict[str, float]:
    """Uniform random-search baseline over the declared search box under identical archive and evaluation counting."""
    rng = random.Random(seed)
    adapter = OrigamiAdapter()
    archive = _make_archive()
    eval_count = 0
    for idx in range(iterations):
        cfg = _sample_uniform_random_config(rng)
        cand = adapter.compile_candidate(cfg, candidate_id=f"rand-{seed}-{idx:04d}")
        ok, _ = validate_tier0(cand)
        if not ok:
            continue
        eval_benchmark.evaluate_candidate(cand)
        eval_count += 1
        archive.add_candidate(cand)
    elites = archive.get_elites()
    best = archive.get_global_best()
    best_score = float(best.benchmark.composite_score) if (best and best.benchmark and best.benchmark.valid) else 0.0
    qd_score = float(sum(e.benchmark.composite_score for e in elites if e.benchmark and e.benchmark.valid))
    top_rob = _evaluate_top_robustness(best, robustness_eval, seed=seed)
    return {
        "best_score": best_score,
        "qd_score": qd_score,
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
        "total_evaluations": float(eval_count),
        "top_robustness_score": top_rob,
    }


def _run_variant(
    variant: str,
    iterations: int,
    seed: int,
    bootstrap_count: int,
    mcts_iterations: int,
    batch_size: int,
    eval_benchmark: DeterministicFlightBenchmark,
    robustness_eval: RobustnessEvaluator,
) -> Dict[str, float]:
    if variant == "random_search":
        return _run_random_search(
            iterations=iterations + bootstrap_count,
            seed=seed,
            eval_benchmark=eval_benchmark,
            robustness_eval=robustness_eval,
        )

    use_surrogate = variant != "no_surrogate"
    train_pert = 0.0 if variant == "no_perturbation" else 0.25
    train_bench_raw = DeterministicFlightBenchmark(
        duration_s=eval_benchmark.duration_s,
        dt=eval_benchmark.dt,
        device=eval_benchmark.device,
        perturbation_weight=train_pert,
    )
    train_bench = _CountingBenchmarkProxy(train_bench_raw)
    archive = _make_archive()
    engine = MAPElitesEngine(
        archive=archive,
        adapter=OrigamiAdapter(),
        benchmark=train_bench,  # type: ignore[arg-type]
        seed=seed,
        use_surrogate=use_surrogate,
    )
    if variant == "no_mcts":
        _bootstrap_random_population(engine, count=bootstrap_count)
    else:
        engine.bootstrap_population(count=bootstrap_count, mcts_iterations=int(mcts_iterations))
    if batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)

    # Re-evaluate all elites on the shared canonical benchmark (perturbation_weight=0.25) and purge invalid cells
    elites = archive.get_elites()
    if train_pert != eval_benchmark.perturbation_weight and elites:
        eval_benchmark.evaluate_batch(elites)
        for cell_key, (_, cand) in list(archive.cells.items()):
            if cand.benchmark is None or not cand.benchmark.valid:
                archive.cells.pop(cell_key, None)
    valid_elites = [e for e in archive.get_elites() if e.benchmark and e.benchmark.valid]
    scores = [float(e.benchmark.composite_score) for e in valid_elites if e.benchmark is not None]
    best = max(
        valid_elites,
        key=lambda e: float(e.benchmark.composite_score) if e.benchmark is not None else -1.0,
        default=None,
    )
    top_rob = _evaluate_top_robustness(best, robustness_eval, seed=seed)
    return {
        "best_score": max(scores) if scores else 0.0,
        "qd_score": float(sum(scores)),
        "coverage": float(archive.coverage()),
        "elites": float(len(valid_elites)),
        "total_evaluations": float(train_bench.eval_count),
        "top_robustness_score": top_rob,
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


def _cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    if not x or not y:
        return 0.0
    diff = np.asarray(x, dtype=float)[:, None] - np.asarray(y, dtype=float)[None, :]
    return float(np.mean(np.sign(diff)))


def _paired_wilcoxon_p(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import wilcoxon

    if len(x) != len(y) or len(x) < 2:
        return 1.0
    diffs = [float(a) - float(b) for a, b in zip(x, y)]
    if all(abs(d) <= 1.0e-15 for d in diffs):
        return 1.0
    _, p = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
    return float(p)


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = min(1.0, max(rmax, float(pvals[idx]) * (m - rank)))
        adj[idx] = rmax
    return adj


def _run_variant_seed_worker(
    task: Tuple[str, int, int, int, int, int, float],
) -> Tuple[str, int, Dict[str, float]]:
    variant, seed, iterations, bootstrap_count, mcts_iterations, batch_size, duration_s = task
    eval_bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    robustness_eval = RobustnessEvaluator(benchmark=eval_bench, duration_s=duration_s, dt=0.002, device="cpu")
    metrics = _run_variant(
        variant=variant,
        iterations=iterations,
        seed=int(seed),
        bootstrap_count=bootstrap_count,
        mcts_iterations=mcts_iterations,
        batch_size=batch_size,
        eval_benchmark=eval_bench,
        robustness_eval=robustness_eval,
    )
    metrics["seed"] = float(seed)
    return variant, int(seed), metrics


def run_paper_benchmarks(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    iterations: int = 24,
    bootstrap_count: int = 3,
    mcts_iterations: int = 12,
    batch_size: int = 4,
    duration_s: float = 6.0,
    variants: Sequence[str] = ("full_milcy", "no_surrogate", "no_perturbation", "no_mcts", "random_search"),
    output_dir: Path | None = None,
    workers: int = 1,
) -> Dict[str, Any]:
    """Execute multi-seed ablation & reference baseline benchmark suite."""
    from scipy.stats import mannwhitneyu

    eval_bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    robustness_eval = RobustnessEvaluator(benchmark=eval_bench, duration_s=duration_s, dt=0.002, device="cpu")
    adapter = OrigamiAdapter()

    ref_results: Dict[str, Dict[str, float]] = {}
    for name, cfg in reference_hand_designs().items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        tier0_ok, tier0_reasons = validate_tier0(cand)
        if not tier0_ok:
            raise AssertionError(f"Reference design '{name}' failed validate_tier0: {tier0_reasons}")
        res = eval_bench.evaluate_candidate(cand)
        if not res.valid:
            raise AssertionError(f"Reference design '{name}' failed benchmark evaluation")
        rob = robustness_eval.evaluate(cand, seed=int(seeds[0]) if seeds else 42)
        ref_results[name] = {
            "composite_score": float(res.composite_score),
            "low_distance_m": float(res.low_speed.distance_m),
            "mid_distance_m": float(res.mid_speed.distance_m),
            "robustness_score": float(rob.overall_robustness_score),
            "valid": 1.0,
        }

    per_variant_runs: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
    n_workers = max(1, int(workers))
    tasks = [
        (v, int(s), iterations, bootstrap_count, mcts_iterations, batch_size, float(duration_s))
        for v in variants
        for s in seeds
    ]
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as pool:
            results_map: Dict[Tuple[str, int], Dict[str, float]] = {
                (v_out, s_out): m_out for v_out, s_out, m_out in pool.map(_run_variant_seed_worker, tasks)
            }
        for v in variants:
            for s in seeds:
                per_variant_runs[v].append(results_map[(v, int(s))])
    else:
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
                    robustness_eval=robustness_eval,
                )
                run_metrics["seed"] = float(s)
                per_variant_runs[v].append(run_metrics)

    summary: Dict[str, Any] = {}
    ref_best = [r["best_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_qd = [r["qd_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_rob = [r["top_robustness_score"] for r in per_variant_runs.get("full_milcy", [])]
    for v, runs in per_variant_runs.items():
        bests = [r["best_score"] for r in runs]
        qds = [r["qd_score"] for r in runs]
        covs = [r["coverage"] for r in runs]
        robs = [r["top_robustness_score"] for r in runs]
        evals = [r["total_evaluations"] for r in runs]
        entry: Dict[str, Any] = {
            "best_score": _summarize_values(bests),
            "qd_score": _summarize_values(qds),
            "coverage": _summarize_values(covs),
            "top_robustness_score": _summarize_values(robs),
            "total_evaluations": _summarize_values(evals),
        }
        if v != "full_milcy" and len(ref_best) >= 2 and len(bests) >= 2:
            for m_key, ref_vals, alt_vals in (
                ("best", ref_best, bests),
                ("qd", ref_qd, qds),
                ("robustness", ref_rob, robs),
            ):
                _, p_mw = mannwhitneyu(ref_vals, alt_vals, alternative="two-sided")
                entry[f"mannwhitney_p_vs_full_{m_key}"] = float(p_mw)
                entry[f"wilcoxon_p_vs_full_{m_key}"] = _paired_wilcoxon_p(ref_vals, alt_vals)
                entry[f"cliffs_delta_vs_full_{m_key}"] = _cliffs_delta(ref_vals, alt_vals)
        summary[v] = entry

    mw_keys = [
        (v, m_key)
        for v, entry in summary.items()
        for m_key in ("best", "qd", "robustness")
        if f"mannwhitney_p_vs_full_{m_key}" in entry
    ]
    if mw_keys:
        adj_mw = _holm_bonferroni([summary[v][f"mannwhitney_p_vs_full_{m}"] for v, m in mw_keys])
        adj_wx = _holm_bonferroni([summary[v][f"wilcoxon_p_vs_full_{m}"] for v, m in mw_keys])
        for (v, m_key), p_mw_adj, p_wx_adj in zip(mw_keys, adj_mw, adj_wx):
            summary[v][f"holm_adjusted_p_vs_full_{m_key}"] = p_mw_adj
            summary[v][f"mannwhitney_p_holm_vs_full_{m_key}"] = p_mw_adj
            summary[v][f"holm_adjusted_wilcoxon_p_vs_full_{m_key}"] = p_wx_adj

    ref_archive = _make_archive()
    cal_prof = load_calibration_profile()
    report: Dict[str, Any] = {
        "git_commit": _get_git_commit(),
        "cfd_calibration_version": str(getattr(cal_prof, "version", "unknown")),
        "seeds": [int(s) for s in seeds],
        "iterations": int(iterations),
        "bootstrap_count": int(bootstrap_count),
        "mcts_iterations": int(mcts_iterations),
        "batch_size": int(batch_size),
        "duration_s": float(duration_s),
        "grid_bins": list(ref_archive.bins),
        "grid_ranges": [list(r) for r in ref_archive.ranges],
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
            (
                f"Commit: `{report['git_commit']}` | CFD Calibration: `{report['cfd_calibration_version']}` "
                f"| Seeds: {list(seeds)} | Iterations: {iterations} | Duration: {duration_s}s "
                f"| Batch: {batch_size} | MCTS: {mcts_iterations} | Grid: {report['grid_bins']}"
            ),
            "",
            "## Variant Comparison (Stage 2 + Stage 4 Robustness)",
            "",
            (
                "| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) "
                "| QD Score (mean +/- std; med / IQR) | Coverage (mean) "
                "| Stage 4 Robustness (mean +/- std; med / IQR) "
                "| Holm-adjusted MW p vs full (Best / QD / Rob) "
                "| Cliff's delta vs full (Best / QD / Rob) |"
            ),
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for v in variants:
            sv = summary[v]
            if "mannwhitney_p_holm_vs_full_best" in sv:
                p_str = (
                    f"{sv['mannwhitney_p_holm_vs_full_best']:.4f} / "
                    f"{sv['mannwhitney_p_holm_vs_full_qd']:.4f} / "
                    f"{sv['mannwhitney_p_holm_vs_full_robustness']:.4f}"
                )
                d_str = (
                    f"{sv['cliffs_delta_vs_full_best']:+.3f} / "
                    f"{sv['cliffs_delta_vs_full_qd']:+.3f} / "
                    f"{sv['cliffs_delta_vs_full_robustness']:+.3f}"
                )
            else:
                p_str = "-"
                d_str = "-"
            bs = sv["best_score"]
            qd = sv["qd_score"]
            rb = sv["top_robustness_score"]
            md_lines.append(
                f"| `{v}` | {sv['total_evaluations']['mean']:.1f} "
                f"| {bs['mean']:.3f} +/- {bs['std']:.3f} ({bs['median']:.3f} / {bs['iqr']:.3f}) "
                f"| {qd['mean']:.3f} +/- {qd['std']:.3f} ({qd['median']:.3f} / {qd['iqr']:.3f}) "
                f"| {sv['coverage']['mean']:.3f} "
                f"| {rb['mean']:.3f} +/- {rb['std']:.3f} ({rb['median']:.3f} / {rb['iqr']:.3f}) "
                f"| {p_str} | {d_str} |"
            )

        md_lines.extend(
            [
                "",
                "## Hand-Designed Reference Baselines (Tier-0 Validated)",
                "",
                "| Reference Design | Tier 0 Valid | Composite Score | Low Speed Dist (m) | Mid Speed Dist (m) | Stage 4 Robustness |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, rr in ref_results.items():
            md_lines.append(
                f"| `{name}` | {'YES' if rr['valid'] >= 0.5 else 'NO'} "
                f"| {rr['composite_score']:.4f} | {rr['low_distance_m']:.2f} "
                f"| {rr['mid_distance_m']:.2f} | {rr['robustness_score']:.4f} |"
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
    parser.add_argument("--duration-s", type=float, default=6.0)
    parser.add_argument(
        "--variants",
        type=str,
        default="full_milcy,no_surrogate,no_perturbation,no_mcts,random_search",
    )
    parser.add_argument("--output-dir", type=str, default="output/paper_benchmarks")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    seed_list = [int(tok.strip()) for tok in args.seeds.split(",") if tok.strip()]
    variant_list = [tok.strip() for tok in args.variants.split(",") if tok.strip()]
    rep = run_paper_benchmarks(
        seeds=seed_list,
        iterations=args.iterations,
        bootstrap_count=args.bootstrap_count,
        mcts_iterations=args.mcts_iterations,
        batch_size=args.batch_size,
        duration_s=args.duration_s,
        variants=variant_list,
        output_dir=Path(args.output_dir),
        workers=args.workers,
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
