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
import hashlib
import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
        st = [float(x) for x in me.get("stability_range", [0.00, 0.30])]
        ar = [float(x) for x in me.get("aspect_ratio_range", [0.62, 1.25])]
        return (b[0], b[1], b[2]), ((wl[0], wl[1]), (st[0], st[1]), (ar[0], ar[1]))
    default_grid = MAPElitesGridArchive()
    return default_grid.bins, default_grid.ranges


ARCHIVE_BINS, ARCHIVE_RANGES = _load_archive_ssot()


def reference_hand_designs() -> Dict[str, ParametricOrigamiConfig]:
    """Return reproducible, strict_v2 hand-foldable pure A4 80gsm no-ballast reference baselines.

    All three reference airframes avoid sub-millimeter 4-valent elevon/winglet gussets
    (elevon=0.0 deg with winglets) and sub-7 mm multi-layer nose creases (fold_count=4,
    symmetric tip tuck 16.8 mm total / 8.4 mm half-width, min panel width >= 4.69 mm).
    """
    return {
        "ref_classic_dart": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.09),
            wing=ParametricWingSpec(
                wingspan_ratio=0.52,
                dihedral_deg=4.0,
                elevon_left_deg=0.0,
                elevon_right_deg=0.0,
                winglet_angle_deg=45.0,
                has_winglet=True,
            ),
            paper_gsm=80.0,
        ),
        "ref_balanced_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.08),
            wing=ParametricWingSpec(
                wingspan_ratio=0.58,
                dihedral_deg=3.5,
                elevon_left_deg=0.0,
                elevon_right_deg=0.0,
                winglet_angle_deg=50.0,
                has_winglet=True,
            ),
            paper_gsm=80.0,
        ),
        "ref_wide_glider": ParametricOrigamiConfig(
            nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.65, nose_length_ratio=0.30, nose_ballast_g=0.0),
            keel=ParametricKeelSpec(keel_depth_ratio=0.07),
            wing=ParametricWingSpec(
                wingspan_ratio=0.66,
                dihedral_deg=4.5,
                elevon_left_deg=0.0,
                elevon_right_deg=0.0,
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


def _get_git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _get_git_diff_sha256() -> str:
    """Return SHA-256 of current uncommitted working-tree diff + status (empty-diff hash when clean)."""
    try:
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        diff_out = subprocess.check_output(
            ["git", "diff", "HEAD"],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        return hashlib.sha256(status_out + b"\n--DIFF--\n" + diff_out).hexdigest()
    except Exception:
        return "unknown"


def _get_input_hashes() -> Dict[str, str]:
    """Return SHA-256 hashes of canonical benchmark configuration and CFD calibration inputs."""
    hashes: Dict[str, str] = {}
    for rel in ("config/milcy_map_elites.yaml", "config/cfd_calibration.json"):
        fp = Path(_REPO_ROOT) / rel
        if fp.exists():
            hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        else:
            hashes[rel] = "missing"
    return hashes


def parse_seed_spec(spec: str) -> List[int]:
    """Parse comma-separated seeds and inclusive ranges like '42..61' or '42-61'."""
    seeds: List[int] = []
    for raw_tok in spec.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        sep = ".." if ".." in tok else ("-" if "-" in tok and not tok.startswith("-") else None)
        if sep is not None:
            parts = tok.split(sep, 1)
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
            if hi < lo:
                raise ValueError(f"Invalid descending seed range: {tok!r}")
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(tok))
    if not seeds:
        raise ValueError(f"Empty seed specification: {spec!r}")
    return seeds


class BudgetExceededError(RuntimeError):
    """Raised when a benchmark run attempts to exceed its hard physical evaluation budget."""


class _CountingBenchmarkProxy:
    """Thin proxy counting exact physical benchmark evaluations with optional hard budget guard."""

    def __init__(self, inner: DeterministicFlightBenchmark, max_evaluations: Optional[int] = None) -> None:
        self._inner = inner
        self.eval_count: int = 0
        self.max_evaluations: Optional[int] = int(max_evaluations) if max_evaluations is not None else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @property
    def remaining(self) -> Optional[int]:
        if self.max_evaluations is None:
            return None
        return max(0, self.max_evaluations - self.eval_count)

    def _consume(self, n: int) -> None:
        if self.max_evaluations is not None and (self.eval_count + n) > self.max_evaluations:
            raise BudgetExceededError(
                f"Evaluation budget exceeded: requested +{n} at {self.eval_count}/{self.max_evaluations}"
            )
        self.eval_count += n

    def evaluate_candidate(self, candidate: Any) -> Any:
        self._consume(1)
        return self._inner.evaluate_candidate(candidate)

    def evaluate_batch(self, candidates: Sequence[Any]) -> Any:
        self._consume(len(candidates))
        return self._inner.evaluate_batch(candidates)


class _CountingAdapterProxy:
    """Thin proxy counting candidate compilations and Tier-0 rejections without altering compilation."""

    def __init__(self, inner: OrigamiAdapter) -> None:
        self._inner = inner
        self.compile_count: int = 0
        self.tier0_rejected: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def compile_candidate(self, *args: Any, **kwargs: Any) -> Any:
        cand = self._inner.compile_candidate(*args, **kwargs)
        self.compile_count += 1
        if cand.metadata.get("tier0_valid") is False:
            self.tier0_rejected += 1
        return cand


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


def _run_random_search(
    iterations: int,
    seed: int,
    eval_benchmark: DeterministicFlightBenchmark,
    robustness_eval: RobustnessEvaluator,
    eval_budget: Optional[int] = None,
    strict_budget: bool = True,
    strict_v2: bool = False,
) -> Dict[str, float]:
    """Uniform random-search baseline over the declared search box under identical archive and evaluation counting."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    adapter = (OrigamiAdapter(strict_v2=True) if strict_v2 else OrigamiAdapter())
    archive = _make_archive()
    bench_proxy = _CountingBenchmarkProxy(eval_benchmark, max_evaluations=eval_budget)
    proposals = 0
    tier0_rejected = 0
    if eval_budget is not None:
        max_attempts = max(int(eval_budget) * 25, 200)
        while bench_proxy.eval_count < eval_budget and proposals < max_attempts:
            cfg = _sample_uniform_random_config(rng)
            cand = adapter.compile_candidate(cfg, candidate_id=f"rand-{seed}-{proposals:05d}")
            proposals += 1
            ok, _ = validate_tier0(cand)
            if not ok:
                tier0_rejected += 1
                continue
            bench_proxy.evaluate_candidate(cand)
            archive.add_candidate(cand)
        if strict_budget and bench_proxy.eval_count != eval_budget:
            raise RuntimeError(
                f"random_search seed={seed} reached {bench_proxy.eval_count} != eval_budget={eval_budget}"
            )
    else:
        for idx in range(iterations):
            cfg = _sample_uniform_random_config(rng)
            cand = adapter.compile_candidate(cfg, candidate_id=f"rand-{seed}-{idx:04d}")
            proposals += 1
            ok, _ = validate_tier0(cand)
            if not ok:
                tier0_rejected += 1
                continue
            bench_proxy.evaluate_candidate(cand)
            archive.add_candidate(cand)
    elites = archive.get_elites()
    best = archive.get_global_best()
    best_score = float(best.benchmark.composite_score) if (best and best.benchmark and best.benchmark.valid) else 0.0
    qd_score = float(sum(e.benchmark.composite_score for e in elites if e.benchmark and e.benchmark.valid))
    top_rob = _evaluate_top_robustness(best, robustness_eval, seed=seed)
    wall_s = time.perf_counter() - t0
    budget_ok = 1.0 if (eval_budget is None or bench_proxy.eval_count == eval_budget) else 0.0
    return {
        "best_score": best_score,
        "qd_score": qd_score,
        "coverage": float(archive.coverage()),
        "elites": float(len(elites)),
        "total_evaluations": float(bench_proxy.eval_count),
        "bootstrap_evaluations": 0.0,
        "search_evaluations": float(bench_proxy.eval_count),
        "total_proposals": float(proposals),
        "tier0_rejected_proposals": float(tier0_rejected),
        "canonical_re_evals": 0.0,
        "eval_budget_target": float(eval_budget) if eval_budget is not None else 0.0,
        "budget_exact": budget_ok,
        "wall_time_s": round(wall_s, 4),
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
    eval_budget: Optional[int] = None,
    strict_budget: bool = True,
    strict_v2: bool = False,
) -> Dict[str, float]:
    if variant == "random_search":
        return _run_random_search(
            iterations=iterations + bootstrap_count,
            seed=seed,
            eval_benchmark=eval_benchmark,
            robustness_eval=robustness_eval,
            eval_budget=eval_budget,
            strict_budget=strict_budget,
            strict_v2=strict_v2,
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
    train_bench = _CountingBenchmarkProxy(train_bench_raw, max_evaluations=eval_budget)
    adapter_proxy = _CountingAdapterProxy((OrigamiAdapter(strict_v2=True) if strict_v2 else OrigamiAdapter()))
    archive = _make_archive()
    engine = MAPElitesEngine(
        archive=archive,
        adapter=adapter_proxy,  # type: ignore[arg-type]
        benchmark=train_bench,  # type: ignore[arg-type]
        seed=seed,
        use_surrogate=use_surrogate,
    )
    eff_boot = min(int(bootstrap_count), int(eval_budget)) if eval_budget is not None else int(bootstrap_count)
    try:
        if eff_boot > 0:
            if variant == "no_mcts":
                _bootstrap_random_population(engine, count=eff_boot)
            else:
                engine.bootstrap_population(count=eff_boot, mcts_iterations=int(mcts_iterations))
    except BudgetExceededError:
        pass
    bootstrap_evals = train_bench.eval_count
    boot_compiles = adapter_proxy.compile_count
    boot_rejected = adapter_proxy.tier0_rejected

    if eval_budget is not None:
        max_rounds = max(int(eval_budget) * 20, 200)
        rounds = 0
        while train_bench.eval_count < eval_budget and rounds < max_rounds:
            rem = eval_budget - train_bench.eval_count
            step_n = min(max(1, int(batch_size)), rem)
            try:
                if step_n > 1:
                    engine.run_batch_iterations(step_n, batch_size=step_n)
                else:
                    engine.run_iterations(1)
            except BudgetExceededError:
                break
            rounds += 1
        if strict_budget and train_bench.eval_count != eval_budget:
            raise RuntimeError(
                f"Variant {variant} seed={seed} reached {train_bench.eval_count} != eval_budget={eval_budget}"
            )
    else:
        if batch_size > 1:
            engine.run_batch_iterations(iterations, batch_size=batch_size)
        else:
            engine.run_iterations(iterations)

    search_evals = train_bench.eval_count - bootstrap_evals
    search_compiles = adapter_proxy.compile_count - boot_compiles
    search_rejected = adapter_proxy.tier0_rejected - boot_rejected

    # Re-evaluate all elites on the shared canonical benchmark (perturbation_weight=0.25) and purge invalid cells
    elites = archive.get_elites()
    canonical_re_evals = 0
    if train_pert != eval_benchmark.perturbation_weight and elites:
        canonical_re_evals = len(elites)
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
    wall_s = time.perf_counter() - t0
    budget_ok = 1.0 if (eval_budget is None or train_bench.eval_count == eval_budget) else 0.0
    return {
        "best_score": max(scores) if scores else 0.0,
        "qd_score": float(sum(scores)),
        "coverage": float(archive.coverage()),
        "elites": float(len(valid_elites)),
        "total_evaluations": float(train_bench.eval_count),
        "bootstrap_evaluations": float(bootstrap_evals),
        "search_evaluations": float(search_evals),
        "total_proposals": float(search_compiles),
        "tier0_rejected_proposals": float(search_rejected),
        "canonical_re_evals": float(canonical_re_evals),
        "eval_budget_target": float(eval_budget) if eval_budget is not None else 0.0,
        "budget_exact": budget_ok,
        "wall_time_s": round(wall_s, 4),
        "top_robustness_score": top_rob,
    }


def _format_pvalue(p: float) -> str:
    """Format p-value for publication tables without printing misleading 0.0000."""
    val = float(p)
    if val < 1.0e-4:
        return "< 1e-4"
    return f"{val:.4f}"


def _bootstrap_mean_ci95(
    vals: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> List[float]:
    """Deterministic percentile bootstrap 95% CI [low, high] for the sample mean."""
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1:
        v = float(arr[0])
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def _summarize_values(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75]) if arr.size > 0 else (0.0, 0.0, 0.0)
    return {
        "mean": float(np.mean(arr)) if arr.size > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "mean_ci95": _bootstrap_mean_ci95(arr),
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


def _paired_bootstrap_ci95(
    x: Sequence[float],
    y: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> List[float]:
    """Deterministic paired-bootstrap 95% CI [low, high] for mean(x - y)."""
    if len(x) != len(y) or len(x) < 2:
        return [0.0, 0.0]
    diffs = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(int(n_resamples), len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [float(lo), float(hi)]


def run_paper_benchmarks(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    iterations: int = 24,
    bootstrap_count: int = 3,
    mcts_iterations: int = 12,
    batch_size: int = 4,
    duration_s: float = 6.0,
    variants: Sequence[str] = ("full_milcy", "no_surrogate", "no_perturbation", "no_mcts", "random_search"),
    output_dir: Path | None = None,
    *,
    eval_budget: Optional[int] = None,
    strict_budget: bool = True,
    resume: bool = False,
    require_clean_tree: bool = False,
    strict_v2: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Execute multi-seed ablation & reference baseline benchmark suite."""
    if require_clean_tree and _get_git_dirty():
        raise RuntimeError(
            "Refusing to generate paper benchmark artifacts on a dirty git working tree "
            "(--require-clean-tree). Commit or stash local changes first."
        )
    from scipy.stats import mannwhitneyu

    eval_bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    robustness_eval = RobustnessEvaluator(benchmark=eval_bench, duration_s=duration_s, dt=0.002, device="cpu")
    adapter = (OrigamiAdapter(strict_v2=True) if strict_v2 else OrigamiAdapter())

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

    ref_archive = _make_archive()
    cal_prof = load_calibration_profile()
    git_commit = _get_git_commit()
    git_dirty = _get_git_dirty()
    git_diff_sha256 = _get_git_diff_sha256()
    input_hashes = _get_input_hashes()
    cfd_cal_ver = str(getattr(cal_prof, "version", "unknown"))

    budget_mode = "exact_eval_budget" if eval_budget is not None else "iterations"
    config_sig: Dict[str, Any] = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_diff_sha256": git_diff_sha256,
        "cfd_calibration_version": cfd_cal_ver,
        "input_hashes": input_hashes,
        "grid_bins": list(ref_archive.bins),
        "grid_ranges": [list(r) for r in ref_archive.ranges],
        "budget_mode": budget_mode,
        "eval_budget": int(eval_budget) if eval_budget is not None else None,
        "iterations": int(iterations),
        "bootstrap_count": int(bootstrap_count),
        "mcts_iterations": int(mcts_iterations),
        "batch_size": int(batch_size),
        "duration_s": float(duration_s),
    }
    ckpt_path: Optional[Path] = (output_dir / "paper_benchmarks_checkpoint.jsonl") if output_dir is not None else None
    cached_runs: Dict[Tuple[str, int], Dict[str, float]] = {}
    failed_attempts_by_variant: Dict[str, int] = {v: 0 for v in variants}
    if resume and ckpt_path is not None and ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("config_signature") != config_sig or "variant" not in rec or "seed" not in rec:
                continue
            rec_status = str(rec.get("status", "completed"))
            v_name = str(rec["variant"])
            if rec_status == "failed":
                if v_name in failed_attempts_by_variant:
                    failed_attempts_by_variant[v_name] += 1
            elif rec_status == "completed" and "metrics" in rec:
                cached_runs[(v_name, int(rec["seed"]))] = dict(rec["metrics"])

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if not resume and ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink()

    total_jobs = len(variants) * len(seeds)
    job_idx = 0
    per_variant_runs: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
    for v in variants:
        for s in seeds:
            job_idx += 1
            key = (v, int(s))
            if key in cached_runs:
                run_metrics = dict(cached_runs[key])
                if verbose:
                    print(
                        f"[{job_idx}/{total_jobs}] {v} seed={int(s)} [resumed]: "
                        f"evals={int(run_metrics['total_evaluations'])} best={run_metrics['best_score']:.3f} "
                        f"qd={run_metrics['qd_score']:.3f}",
                        flush=True,
                    )
            else:
                t_attempt = time.perf_counter()
                try:
                    run_metrics = _run_variant(
                        variant=v,
                        iterations=iterations,
                        seed=int(s),
                        bootstrap_count=bootstrap_count,
                        mcts_iterations=mcts_iterations,
                        batch_size=batch_size,
                        eval_benchmark=eval_bench,
                        robustness_eval=robustness_eval,
                        eval_budget=eval_budget,
                        strict_budget=strict_budget,
                    )
                except Exception as exc:
                    failed_attempts_by_variant[v] = failed_attempts_by_variant.get(v, 0) + 1
                    if ckpt_path is not None:
                        with ckpt_path.open("a", encoding="utf-8") as cf:
                            cf.write(
                                json.dumps(
                                    {
                                        "status": "failed",
                                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                        "config_signature": config_sig,
                                        "variant": v,
                                        "seed": int(s),
                                        "error_type": type(exc).__name__,
                                        "error_message": str(exc),
                                        "wall_time_s": round(time.perf_counter() - t_attempt, 4),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            cf.flush()
                    raise
                run_metrics["seed"] = float(s)
                if ckpt_path is not None:
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(
                            json.dumps(
                                {
                                    "status": "completed",
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "config_signature": config_sig,
                                    "variant": v,
                                    "seed": int(s),
                                    "metrics": run_metrics,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        cf.flush()
                if verbose:
                    print(
                        f"[{job_idx}/{total_jobs}] {v} seed={int(s)}: "
                        f"evals={int(run_metrics['total_evaluations'])} "
                        f"(boot={int(run_metrics['bootstrap_evaluations'])}, search={int(run_metrics['search_evaluations'])}) "
                        f"best={run_metrics['best_score']:.3f} qd={run_metrics['qd_score']:.3f} "
                        f"cov={run_metrics['coverage']:.3f} ({run_metrics['wall_time_s']:.1f}s)",
                        flush=True,
                    )
            per_variant_runs[v].append(run_metrics)

    summary: Dict[str, Any] = {}
    ref_best = [r["best_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_qd = [r["qd_score"] for r in per_variant_runs.get("full_milcy", [])]
    ref_cov = [r["coverage"] for r in per_variant_runs.get("full_milcy", [])]
    ref_rob = [r["top_robustness_score"] for r in per_variant_runs.get("full_milcy", [])]
    for v, runs in per_variant_runs.items():
        bests = [r["best_score"] for r in runs]
        qds = [r["qd_score"] for r in runs]
        covs = [r["coverage"] for r in runs]
        robs = [r["top_robustness_score"] for r in runs]
        evals = [r["total_evaluations"] for r in runs]
        boot_evals = [r.get("bootstrap_evaluations", 0.0) for r in runs]
        entry: Dict[str, Any] = {
            "best_score": _summarize_values(bests),
            "qd_score": _summarize_values(qds),
            "coverage": _summarize_values(covs),
            "top_robustness_score": _summarize_values(robs),
            "total_evaluations": _summarize_values(evals),
            "bootstrap_evaluations": _summarize_values(boot_evals),
            "all_runs_budget_exact": all(r.get("budget_exact", 1.0) >= 0.5 for r in runs),
            "failed_attempts": int(failed_attempts_by_variant.get(v, 0)),
        }
        if v != "full_milcy" and len(ref_best) >= 2 and len(bests) >= 2:
            for m_key, ref_vals, alt_vals in (
                ("best", ref_best, bests),
                ("qd", ref_qd, qds),
                ("coverage", ref_cov, covs),
                ("robustness", ref_rob, robs),
            ):
                _, p_mw = mannwhitneyu(ref_vals, alt_vals, alternative="two-sided")
                entry[f"mannwhitney_p_vs_full_{m_key}"] = float(p_mw)
                entry[f"wilcoxon_p_vs_full_{m_key}"] = _paired_wilcoxon_p(ref_vals, alt_vals)
                entry[f"cliffs_delta_vs_full_{m_key}"] = _cliffs_delta(ref_vals, alt_vals)
                entry[f"paired_bootstrap_ci95_vs_full_{m_key}"] = _paired_bootstrap_ci95(ref_vals, alt_vals)
        summary[v] = entry

    mw_keys = [
        (v, m_key)
        for v, entry in summary.items()
        for m_key in ("best", "qd", "coverage", "robustness")
        if f"mannwhitney_p_vs_full_{m_key}" in entry
    ]
    if mw_keys:
        adj_mw = _holm_bonferroni([summary[v][f"mannwhitney_p_vs_full_{m}"] for v, m in mw_keys])
        adj_wx = _holm_bonferroni([summary[v][f"wilcoxon_p_vs_full_{m}"] for v, m in mw_keys])
        for (v, m_key), p_mw_adj, p_wx_adj in zip(mw_keys, adj_mw, adj_wx):
            summary[v][f"holm_adjusted_p_vs_full_{m_key}"] = p_mw_adj
            summary[v][f"mannwhitney_p_holm_vs_full_{m_key}"] = p_mw_adj
            summary[v][f"holm_adjusted_wilcoxon_p_vs_full_{m_key}"] = p_wx_adj

    total_failed_attempts = sum(failed_attempts_by_variant.values())
    total_completed_runs = sum(len(rs) for rs in per_variant_runs.values())
    attempt_failure_rate = (
        float(total_failed_attempts) / float(total_completed_runs + total_failed_attempts)
        if (total_completed_runs + total_failed_attempts) > 0
        else 0.0
    )
    report: Dict[str, Any] = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_diff_sha256": git_diff_sha256,
        "input_hashes": input_hashes,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "budget_mode": budget_mode,
        "eval_budget": int(eval_budget) if eval_budget is not None else None,
        "metric_hierarchy": {
            "primary": ["qd_score", "best_score"],
            "secondary": ["coverage", "top_robustness_score"],
        },
        "failed_attempts": {
            "by_variant": dict(failed_attempts_by_variant),
            "total": int(total_failed_attempts),
            "attempt_failure_rate": round(attempt_failure_rate, 6),
        },
        "cfd_calibration_version": cfd_cal_ver,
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
                f"| Seeds: {list(seeds)} | "f"{('Eval Budget: ' + str(eval_budget) + ' (bootstrap-inclusive)') if eval_budget is not None else ('Iterations: ' + str(iterations))} "f"| Duration: {duration_s}s "
                f"| Batch: {batch_size} | MCTS: {mcts_iterations} | Grid: {report['grid_bins']}"
            ),
            "",
            "## Variant Comparison (Stage 2 + Stage 4 Robustness)",
            "",
            (
                "| Variant | Evals (mean) | Best Score (mean +/- std; med / IQR) "
                "| QD Score (mean +/- std; med / IQR) | Coverage (mean) "
                "| Stage 4 Robustness (mean +/- std; med / IQR) "
                "| p-val vs full (Best / QD / Rob) |"
            ),
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for v in variants:
            sv = summary[v]
            if "mannwhitney_p_vs_full_best" in sv:
                p_str = (
                    f"{_format_pvalue(sv['mannwhitney_p_vs_full_best'])} / "
                    f"{_format_pvalue(sv['mannwhitney_p_vs_full_qd'])} / "
                    f"{_format_pvalue(sv['mannwhitney_p_vs_full_robustness'])}"
                )
            else:
                p_str = "-"
            bs = sv["best_score"]
            qd = sv["qd_score"]
            rb = sv["top_robustness_score"]
            md_lines.append(
                f"| `{v}` | {sv['total_evaluations']['mean']:.1f} "
                f"| {bs['mean']:.3f} +/- {bs['std']:.3f} ({bs['median']:.3f} / {bs['iqr']:.3f}) "
                f"| {qd['mean']:.3f} +/- {qd['std']:.3f} ({qd['median']:.3f} / {qd['iqr']:.3f}) "
                f"| {sv['coverage']['mean']:.3f} "
                f"| {rb['mean']:.3f} +/- {rb['std']:.3f} ({rb['median']:.3f} / {rb['iqr']:.3f}) "
                f"| {p_str} |"
            )

        md_lines.extend(
            [
                "",
                "### Multiplicity-Corrected & Paired Effect Sizes (vs `full_milcy`)",
                "",
                "> **Metric Hierarchy:** Primary = `qd_score`, `best_score`; Secondary = `coverage`, `top_robustness_score`.",
                "",
                "| Variant | Holm-Adj MW p (Best / QD / Rob) | Paired Wilcoxon p (Best / QD / Rob) | Cliff's delta (Best / QD / Rob) | Coverage (Holm MW p / Wilcoxon p / Cliff's d) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for v in variants:
            sv = summary[v]
            if "holm_adjusted_p_vs_full_best" in sv:
                hm_str = (
                    f"{_format_pvalue(sv['holm_adjusted_p_vs_full_best'])} / "
                    f"{_format_pvalue(sv['holm_adjusted_p_vs_full_qd'])} / "
                    f"{_format_pvalue(sv['holm_adjusted_p_vs_full_robustness'])}"
                )
                wx_str = (
                    f"{_format_pvalue(sv['wilcoxon_p_vs_full_best'])} / "
                    f"{_format_pvalue(sv['wilcoxon_p_vs_full_qd'])} / "
                    f"{_format_pvalue(sv['wilcoxon_p_vs_full_robustness'])}"
                )
                cd_str = (
                    f"{sv['cliffs_delta_vs_full_best']:+.3f} / "
                    f"{sv['cliffs_delta_vs_full_qd']:+.3f} / "
                    f"{sv['cliffs_delta_vs_full_robustness']:+.3f}"
                )
                cov_str = (
                    f"{_format_pvalue(sv['holm_adjusted_p_vs_full_coverage'])} / "
                    f"{_format_pvalue(sv['wilcoxon_p_vs_full_coverage'])} / "
                    f"{sv['cliffs_delta_vs_full_coverage']:+.3f}"
                )
            else:
                hm_str = wx_str = cd_str = cov_str = "-"
            md_lines.append(f"| `{v}` | {hm_str} | {wx_str} | {cd_str} | {cov_str} |")
        if len(seeds) < 6:
            min_wx_p = 2.0 / float(1 << len(seeds))
            md_lines.append("")
            md_lines.append(
                f"> **Low-Seed Power Warning:** `n = {len(seeds)}` seeds (< 6); the minimum attainable two-sided "
                f"paired Wilcoxon p-value is `{_format_pvalue(min_wx_p)}` (> 0.05 for n <= 5), so non-significant p-values "
                "cannot rule out real differences; interpret together with Cliff's delta effect sizes."
            )

        md_lines.extend(
            [
                "",
                "### Bootstrap 95% Confidence Intervals for Variant Means (2,000 resamples)",
                "",
                "| Variant | Best Score 95% CI | QD Score 95% CI | Coverage 95% CI | Stage 4 Robustness 95% CI |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for v in variants:
            sv = summary[v]
            b_ci = sv["best_score"]["mean_ci95"]
            q_ci = sv["qd_score"]["mean_ci95"]
            c_ci = sv["coverage"]["mean_ci95"]
            r_ci = sv["top_robustness_score"]["mean_ci95"]
            md_lines.append(
                f"| `{v}` | [{b_ci[0]:.3f}, {b_ci[1]:.3f}] "
                f"| [{q_ci[0]:.3f}, {q_ci[1]:.3f}] "
                f"| [{c_ci[0]:.3f}, {c_ci[1]:.3f}] "
                f"| [{r_ci[0]:.3f}, {r_ci[1]:.3f}] |"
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
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Comma-separated seeds or ranges (e.g. 42..61)")
    parser.add_argument("--iterations", type=int, default=24, help="Legacy proposal iterations (ignored when --eval-budget is set)")
    parser.add_argument("--eval-budget", type=int, default=None, help="Exact total physical evaluations per run (bootstrap-inclusive)")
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
    parser.add_argument("--resume", action="store_true", help="Resume from paper_benchmarks_checkpoint.jsonl in --output-dir")
    parser.add_argument(
        "--require-clean-tree",
        action="store_true",
        help="Abort with non-zero exit if the git working tree has uncommitted changes",
    )
    parser.add_argument("--strict-v2", action="store_true", help="Enforce strict_v2 physical hand-foldability Tier-0 constraints")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-run progress logging")
    args = parser.parse_args()
    seed_list = parse_seed_spec(args.seeds)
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
        eval_budget=args.eval_budget,
        resume=args.resume,
        require_clean_tree=args.require_clean_tree,
        strict_v2=bool(args.strict_v2),
        verbose=not args.quiet,
    )
    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
