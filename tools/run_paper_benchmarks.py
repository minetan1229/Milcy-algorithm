#!/usr/bin/env python3
"""Reproducible multi-seed ablation & baseline benchmark suite for academic evaluation.

Runs controlled multi-seed comparisons across:
  - full_milcy:        MAP-Elites + SAIL RBF/GP surrogate + perturbation worst-case gate
  - no_surrogate:      MAP-Elites without SAIL surrogate pre-screening
  - no_perturbation:   MAP-Elites without Stage 2 worst-case perturbation gate (perturbation_weight=0)
  - random_search:     Uniform random sampling across the parametric design space under matched physical evaluation budget
Plus fixed reference hand-designed baselines (standard dart, balanced glider, wide-wing glider).

Outputs JSON and Markdown summary tables with mean, std, median, IQR, Mann-Whitney U p-values
(raw and Holm-Bonferroni corrected), Cliff's delta, Vargha-Delaney A12 effect sizes, Stage-4
robustness scores, exact physical evaluation counts, wall-clock runtimes, and provenance metadata.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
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

# Aligned to the proven portrait-A4 uncut reachable AR domain [0.632, 1.210] (ISS-404 / ISS-402)
ARCHIVE_BINS = (6, 6, 6)
ARCHIVE_RANGES = ((0.14, 0.28), (0.10, 0.65), (0.62, 1.25))


def reference_hand_designs() -> Dict[str, ParametricOrigamiConfig]:
    """Return reproducible hand-designed reference paper-airplane baselines."""
    return {
        "ref_classic_dart": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.07),
            wing=ParametricWingSpec(wingspan_ratio=0.62, dihedral_deg=2.5, elevon_left_deg=1.5, elevon_right_deg=1.5, has_winglet=False),
        ),
        "ref_balanced_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.78, dihedral_deg=3.5, elevon_left_deg=2.5, elevon_right_deg=2.5, has_winglet=True),
        ),
        "ref_wide_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=3, taper_ratio=0.75, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(wingspan_ratio=0.88, dihedral_deg=5.0, elevon_left_deg=3.0, elevon_right_deg=3.0, has_winglet=True),
        ),
    }


def _make_archive() -> MAPElitesGridArchive:
    return MAPElitesGridArchive(bins=ARCHIVE_BINS, ranges=ARCHIVE_RANGES)


def _sample_uniform_config(rng: random.Random) -> ParametricOrigamiConfig:
    """Draw a uniform random candidate across the full parametric portrait-A4 design space."""
    has_wl = bool(rng.choice((False, True)))
    el = rng.uniform(-1.5, 5.5)
    return ParametricOrigamiConfig(
        nose=ParametricNoseSpec(
            fold_count=rng.choice((3, 4, 5)),
            taper_ratio=rng.uniform(0.45, 0.82),
            nose_length_ratio=rng.uniform(0.22, 0.36),
            nose_ballast_g=0.0,
        ),
        keel=ParametricKeelSpec(keel_depth_ratio=rng.uniform(0.05, 0.11)),
        wing=ParametricWingSpec(
            wingspan_ratio=rng.uniform(0.56, 0.88),
            dihedral_deg=rng.uniform(0.0, 9.0),
            elevon_left_deg=el,
            elevon_right_deg=el,
            has_winglet=has_wl,
            winglet_angle_deg=rng.uniform(25.0, 85.0) if has_wl else 0.0,
        ),
        paper_gsm=80.0,
    )


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply step-down Holm-Bonferroni family-wise error correction to p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, max(running_max, p_val * float(m - rank)))
        running_max = adj
        adjusted[orig_idx] = adj
    return adjusted


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Cliff's delta effect size in [-1, 1] (positive means x tends to exceed y)."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0
    gt = 0
    lt = 0
    for xi in x:
        for yj in y:
            if xi > yj:
                gt += 1
            elif xi < yj:
                lt += 1
    return float(gt - lt) / float(nx * ny)


def vargha_delaney_a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Vargha-Delaney A12 stochastic superiority in [0, 1] (0.5 = parity)."""
    return 0.5 * (1.0 + cliffs_delta(x, y))


def _evaluate_stage4_best(
    archive: MAPElitesGridArchive,
    rob_eval: RobustnessEvaluator,
    seed: int,
) -> float:
    best = archive.get_global_best()
    if best is None or best.benchmark is None or not best.benchmark.valid:
        return 0.0
    return float(rob_eval.evaluate(best, seed=seed).overall_robustness_score)


def _run_random_search(
    physical_budget: int,
    seed: int,
    eval_benchmark: DeterministicFlightBenchmark,
    rob_eval: RobustnessEvaluator,
) -> Dict[str, float]:
    """Uniform random-search baseline matched to exact physical evaluation budget."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    adapter = OrigamiAdapter()
    archive = _make_archive()
    physical_evals = 0
    tier0_attempts = 0
    max_attempts = max(physical_budget * 8, 64)
    while physical_evals < physical_budget and tier0_attempts < max_attempts:
        cfg = _sample_uniform_config(rng)
        cand = adapter.compile_candidate(cfg, candidate_id=f"rand-{seed}-{tier0_attempts:04d}")
        tier0_attempts += 1
        ok, _ = validate_tier0(cand)
        if not ok:
            continue
        eval_benchmark.evaluate_candidate(cand)
        physical_evals += 1
        archive.add_candidate(cand)
    wall_time_s = time.perf_counter() - t0
    elites = archive.get_elites()
    best = archive.get_global_best()
    best_score = float(best.benchmark.composite_score) if (best and best.benchmark and best.benchmark.valid) else 0.0
    qd_score = float(sum(e.benchmark.composite_score for e in elites if e.benchmark and e.benchmark.valid))
    stage4 = _evaluate_stage4_best(archive, rob_eval, seed=seed)
    return {
        "best_score": best_score,
        "qd_score": qd_score,
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
        "stage4_robustness": stage4,
        "physical_evals": float(physical_evals),
        "tier0_attempts": float(tier0_attempts),
        "wall_time_s": float(wall_time_s),
    }


class _CountingBenchmarkProxy:
    """Thin pass-through wrapper counting physical evaluations without altering benchmark behavior."""

    def __init__(self, inner: DeterministicFlightBenchmark) -> None:
        self._inner = inner
        self.physical_evals: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def evaluate_candidate(self, candidate: Any) -> Any:
        self.physical_evals += 1
        return self._inner.evaluate_candidate(candidate)

    def evaluate_batch(self, candidates: Sequence[Any]) -> Any:
        self.physical_evals += len(candidates)
        return self._inner.evaluate_batch(candidates)


def _run_variant(
    variant: str,
    iterations: int,
    seed: int,
    bootstrap_count: int,
    mcts_iterations: int,
    batch_size: int,
    eval_benchmark: DeterministicFlightBenchmark,
    rob_eval: RobustnessEvaluator,
    random_budget_override: Optional[int] = None,
) -> Dict[str, float]:
    if variant == "random_search":
        budget = random_budget_override if random_budget_override is not None else (iterations + bootstrap_count)
        return _run_random_search(
            physical_budget=budget,
            seed=seed,
            eval_benchmark=eval_benchmark,
            rob_eval=rob_eval,
        )

    t0 = time.perf_counter()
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
        rng_boot = random.Random(seed + 1000)
        attempts = 0
        seeded = 0
        while seeded < max(1, bootstrap_count) and attempts < max(16, bootstrap_count * 12):
            attempts += 1
            cfg_r = _sample_uniform_config(rng_boot)
            cand_r = engine.adapter.compile_candidate(cfg_r, candidate_id=f"rand-boot-{seed}-{attempts:03d}")
            ok_r, _ = validate_tier0(cand_r)
            if not ok_r:
                continue
            train_bench.evaluate_candidate(cand_r)
            obs_r = cand_r.benchmark.composite_score if (cand_r.benchmark and cand_r.benchmark.valid) else 0.0
            engine.surrogate.observe(cand_r.config, obs_r, feasible=bool(cand_r.benchmark and cand_r.benchmark.valid and obs_r > 0.0))
            archive.add_candidate(cand_r)
            seeded += 1
    else:
        engine.bootstrap_population(count=bootstrap_count, mcts_iterations=mcts_iterations)
    if batch_size > 1:
        engine.run_batch_iterations(iterations, batch_size=batch_size)
    else:
        engine.run_iterations(iterations)
    wall_time_s = time.perf_counter() - t0

    # Re-evaluate all elites on the shared canonical benchmark (perturbation_weight=0.25) for fair comparison
    elites = archive.get_elites()
    if train_pert != eval_benchmark.perturbation_weight and elites:
        eval_benchmark.evaluate_batch(elites)
    if variant != "no_trim" and elites:
        from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

        best_e = max(elites, key=lambda c: c.benchmark.composite_score if (c.benchmark and c.benchmark.valid) else 0.0)
        trim_bench = eval_benchmark if train_pert != eval_benchmark.perturbation_weight else train_bench
        NelderMeadTrimOptimizer(
            adapter=engine.adapter,
            benchmark=trim_bench,  # type: ignore[arg-type]
            max_iter=5,
            elevon_bounds=(-4.0, 8.0),
            dihedral_bounds=(0.0, 8.0),
            high_fidelity=False,
        ).optimize_trim(best_e)
    scores = [float(e.benchmark.composite_score) for e in elites if e.benchmark and e.benchmark.valid]
    stage4 = _evaluate_stage4_best(archive, rob_eval, seed=seed)
    return {
        "best_score": max(scores) if scores else 0.0,
        "qd_score": float(sum(scores)),
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
        "stage4_robustness": stage4,
        "physical_evals": float(train_bench.physical_evals),
        "wall_time_s": float(wall_time_s),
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
    variants: Sequence[str] = ("full_milcy", "no_surrogate", "no_mcts", "no_trim", "no_perturbation", "random_search"),
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    """Execute multi-seed ablation & reference baseline benchmark suite."""
    from scipy.stats import mannwhitneyu

    eval_bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob_eval = RobustnessEvaluator(benchmark=eval_bench, duration_s=duration_s, dt=0.002, device="cpu")
    adapter = OrigamiAdapter()

    ref_results: Dict[str, Dict[str, float]] = {}
    for name, cfg in reference_hand_designs().items():
        cand = adapter.compile_candidate(cfg, candidate_id=name)
        res = eval_bench.evaluate_candidate(cand)
        s4 = float(rob_eval.evaluate(cand, seed=42).overall_robustness_score) if res.valid else 0.0
        ref_results[name] = {
            "composite_score": float(res.composite_score) if res.valid else 0.0,
            "low_distance_m": float(res.low_speed.distance_m),
            "mid_distance_m": float(res.mid_speed.distance_m),
            "stage4_robustness": s4,
            "valid": 1.0 if res.valid else 0.0,
        }

    # Run non-random variants first so random_search can match full_milcy's exact per-seed physical_evals budget
    ordered_variants = [v for v in variants if v != "random_search"] + (
        ["random_search"] if "random_search" in variants else []
    )
    per_variant_runs: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
    full_evals_by_seed: Dict[int, int] = {}
    for v in ordered_variants:
        for s in seeds:
            s_int = int(s)
            run_metrics = _run_variant(
                variant=v,
                iterations=iterations,
                seed=s_int,
                bootstrap_count=bootstrap_count,
                mcts_iterations=mcts_iterations,
                batch_size=batch_size,
                eval_benchmark=eval_bench,
                rob_eval=rob_eval,
                random_budget_override=full_evals_by_seed.get(s_int) if v == "random_search" else None,
            )
            run_metrics["seed"] = float(s_int)
            if v == "full_milcy":
                full_evals_by_seed[s_int] = max(1, int(round(run_metrics["physical_evals"])))
            per_variant_runs[v].append(run_metrics)

    summary: Dict[str, Any] = {}
    ref_best = [r["best_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_qd = [r["qd_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_s4 = [r["stage4_robustness"] for r in per_variant_runs.get("full_milcy", [])]

    comp_variants: List[str] = []
    raw_p_best: List[float] = []
    raw_p_qd: List[float] = []
    raw_p_s4: List[float] = []

    for v, runs in per_variant_runs.items():
        bests = [r["best_score"] for r in runs]
        qds = [r["qd_score"] for r in runs]
        covs = [r["coverage"] for r in runs]
        s4s = [r["stage4_robustness"] for r in runs]
        pevals = [r["physical_evals"] for r in runs]
        wtimes = [r["wall_time_s"] for r in runs]
        entry: Dict[str, Any] = {
            "best_score": _summarize_values(bests),
            "qd_score": _summarize_values(qds),
            "coverage": _summarize_values(covs),
            "stage4_robustness": _summarize_values(s4s),
            "physical_evals": _summarize_values(pevals),
            "wall_time_s": _summarize_values(wtimes),
        }
        if v != "full_milcy" and len(ref_best) >= 2 and len(bests) >= 2:
            _, p_best = mannwhitneyu(ref_best, bests, alternative="two-sided")
            _, p_qd = mannwhitneyu(ref_qd, qds, alternative="two-sided")
            _, p_s4 = mannwhitneyu(ref_s4, s4s, alternative="two-sided")
            entry["mannwhitney_p_vs_full_best"] = float(p_best)
            entry["mannwhitney_p_vs_full_qd"] = float(p_qd)
            entry["mannwhitney_p_vs_full_stage4"] = float(p_s4)
            entry["cliffs_delta_vs_full_best"] = cliffs_delta(ref_best, bests)
            entry["cliffs_delta_vs_full_qd"] = cliffs_delta(ref_qd, qds)
            entry["cliffs_delta_vs_full_stage4"] = cliffs_delta(ref_s4, s4s)
            entry["vargha_delaney_a12_vs_full_best"] = vargha_delaney_a12(ref_best, bests)
            entry["vargha_delaney_a12_vs_full_qd"] = vargha_delaney_a12(ref_qd, qds)
            entry["vargha_delaney_a12_vs_full_stage4"] = vargha_delaney_a12(ref_s4, s4s)
            comp_variants.append(v)
            raw_p_best.append(float(p_best))
            raw_p_qd.append(float(p_qd))
            raw_p_s4.append(float(p_s4))
        summary[v] = entry

    if comp_variants:
        holm_best = holm_bonferroni_adjust(raw_p_best)
        holm_qd = holm_bonferroni_adjust(raw_p_qd)
        holm_s4 = holm_bonferroni_adjust(raw_p_s4)
        # Global Holm-Bonferroni across all (variants x 3 metrics) simultaneous comparisons
        m_c = len(comp_variants)
        holm_global = holm_bonferroni_adjust(raw_p_best + raw_p_qd + raw_p_s4)
        for idx_c, v_c in enumerate(comp_variants):
            summary[v_c]["mannwhitney_p_holm_best"] = float(holm_best[idx_c])
            summary[v_c]["mannwhitney_p_holm_qd"] = float(holm_qd[idx_c])
            summary[v_c]["mannwhitney_p_holm_stage4"] = float(holm_s4[idx_c])
            summary[v_c]["mannwhitney_p_holm_global_best"] = float(holm_global[idx_c])
            summary[v_c]["mannwhitney_p_holm_global_qd"] = float(holm_global[m_c + idx_c])
            summary[v_c]["mannwhitney_p_holm_global_stage4"] = float(holm_global[2 * m_c + idx_c])

    provenance = _build_provenance()
    report: Dict[str, Any] = {
        "provenance": provenance,
        "archive_bins": list(ARCHIVE_BINS),
        "archive_ranges": [list(r) for r in ARCHIVE_RANGES],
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
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        md_lines = [
            "# Milcy-algorithm Multi-Seed Ablation & Baseline Benchmark",
            "",
            f"- **Git Commit:** `{provenance['git_commit'][:12]}` | **Seeds:** `{list(seeds)}` | **Iterations:** `{iterations}` | **Duration:** `{duration_s}s`",
            f"- **Archive AR Range:** `{list(ARCHIVE_RANGES[2])}` (aligned to portrait-A4 reachable AR `[0.632, 1.210]`)",
            "",
            "## Reference Hand-Designed Baselines",
            "",
            "| Reference Design | Composite Score | Low-Speed Dist (m) | Mid-Speed Dist (m) | Stage-4 Robustness | Valid |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for rname, rvals in ref_results.items():
            md_lines.append(
                f"| `{rname}` | {rvals['composite_score']:.4f} | {rvals['low_distance_m']:.2f} "
                f"| {rvals['mid_distance_m']:.2f} | {rvals['stage4_robustness']:.4f} | {int(rvals['valid'])} |"
            )
        md_lines.extend(
            [
                "",
                "## Multi-Seed Ablation & Baseline Comparison",
                "",
                "| Variant | Best Score (mean +/- std) | QD Score (mean +/- std) | Stage-4 (mean) | Coverage | Phys Evals | Wall (s) | p_Holm (Best) | p_Holm_global (Best) | Cliff's d (Best) | A12 (Best) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for v in variants:
            sv = summary[v]
            p_str = f"{sv['mannwhitney_p_holm_best']:.4f}" if "mannwhitney_p_holm_best" in sv else "-"
            pg_str = f"{sv['mannwhitney_p_holm_global_best']:.4f}" if "mannwhitney_p_holm_global_best" in sv else "-"
            d_str = f"{sv['cliffs_delta_vs_full_best']:+.3f}" if "cliffs_delta_vs_full_best" in sv else "-"
            a_str = f"{sv['vargha_delaney_a12_vs_full_best']:.3f}" if "vargha_delaney_a12_vs_full_best" in sv else "-"
            md_lines.append(
                f"| `{v}` | {sv['best_score']['mean']:.3f} +/- {sv['best_score']['std']:.3f} "
                f"| {sv['qd_score']['mean']:.3f} +/- {sv['qd_score']['std']:.3f} "
                f"| {sv['stage4_robustness']['mean']:.3f} "
                f"| {sv['coverage']['mean']:.3f} "
                f"| {sv['physical_evals']['mean']:.1f} "
                f"| {sv['wall_time_s']['mean']:.2f} "
                f"| {p_str} | {pg_str} | {d_str} | {a_str} |"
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
