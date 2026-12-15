"""Post-hoc statistical power analysis and TOST equivalence testing on benchmarks.

Addresses peer-review item 6-2: computes observed effect sizes (Cohen's d,
Hedges' g, Cliff's delta), post-hoc power (1 - beta), minimum detectable effect
(MDE at 80% power), and Two One-Sided Tests (TOST) equivalence p-values across
standardized (0.2, 0.5, 0.8 SD) and relative (+/-5%, +/-10%) equivalence margins
for every variant vs `full_milcy` in `docs/data/paper_benchmarks.json`.

Usage:
    python tools/eval_statistical_power_tost.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_JSON = REPO_ROOT / "docs" / "data" / "paper_benchmarks.json"
DEFAULT_OUTPUT_JSON = REPO_ROOT / "docs" / "data" / "statistical_power_tost.json"
DEFAULT_METRICS: Tuple[str, ...] = ("qd_score", "best_score", "coverage")


def _git_meta() -> Dict[str, Any]:
    commit = "unknown"
    dirty = True
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(REPO_ROOT),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        status = (
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=str(REPO_ROOT),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        dirty = bool(status)
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size in [-1, 1] for x vs y."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    gt = int(np.sum(diff > 0))
    lt = int(np.sum(diff < 0))
    return float((gt - lt) / (nx * ny))


def welch_tost(
    x: np.ndarray,
    y: np.ndarray,
    *,
    low_bound: float,
    high_bound: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Two One-Sided Tests (TOST) using Welch's two-sample t-test.

    Null hypothesis of non-equivalence:
      H01: (mean(x) - mean(y)) <= low_bound
      H02: (mean(x) - mean(y)) >= high_bound
    Equivalence is concluded if max(p1, p2) < alpha.
    """
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx = float(np.var(x, ddof=1)) if nx > 1 else 0.0
    vy = float(np.var(y, ddof=1)) if ny > 1 else 0.0
    se = math.sqrt(vx / max(nx, 1) + vy / max(ny, 1))
    diff = mx - my

    if se <= 1.0e-15:
        p1 = 0.0 if diff > low_bound else 1.0
        p2 = 0.0 if diff < high_bound else 1.0
        df = float(max(nx + ny - 2, 1))
    else:
        num = (vx / nx + vy / ny) ** 2
        den = (vx / nx) ** 2 / max(nx - 1, 1) + (vy / ny) ** 2 / max(ny - 1, 1)
        df = float(num / den) if den > 0 else float(max(nx + ny - 2, 1))
        t1 = (diff - low_bound) / se
        t2 = (diff - high_bound) / se
        p1 = float(stats.t.sf(t1, df))
        p2 = float(stats.t.cdf(t2, df))

    p_tost = max(p1, p2)
    return {
        "low_bound": float(low_bound),
        "high_bound": float(high_bound),
        "p_lower": float(p1),
        "p_upper": float(p2),
        "p_tost": float(p_tost),
        "equivalent_at_alpha": bool(p_tost < alpha),
        "df_welch": float(df),
    }


def posthoc_two_sample_power(
    d_abs: float,
    n1: int,
    n2: int,
    *,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Return (posthoc_power, mde_d_at_80pct_power) for a two-sided two-sample t-test."""
    df = max(n1 + n2 - 2, 1)
    n_eff = (n1 * n2) / max(n1 + n2, 1)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))

    if not math.isfinite(d_abs):
        power = float("nan")
    else:
        ncp = abs(d_abs) * math.sqrt(n_eff)
        # P(|T_nc| > t_crit); guard scipy.stats.nct numerical NaN at large ncp
        p_upper = float(stats.nct.sf(t_crit, df, ncp))
        p_lower = float(stats.nct.cdf(-t_crit, df, ncp))
        if not math.isfinite(p_lower):
            p_lower = 0.0
        if not math.isfinite(p_upper):
            # Normal approximation fallback for very large non-centrality parameter
            p_upper = float(stats.norm.sf(t_crit - ncp))
        power = min(1.0, max(0.0, p_upper + p_lower))

    # Solve for MDE (Cohen's d) achieving 80% power via binary search
    lo, hi = 0.0, 10.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        ncp_m = mid * math.sqrt(n_eff)
        pw_m = float(stats.nct.sf(t_crit, df, ncp_m) + stats.nct.cdf(-t_crit, df, ncp_m))
        if pw_m < 0.80:
            lo = mid
        else:
            hi = mid
    mde_80 = 0.5 * (lo + hi)
    return power, mde_80


def analyze_benchmarks(
    benchmarks: Dict[str, Any],
    *,
    baseline_variant: str = "full_milcy",
    metrics: Sequence[str] = DEFAULT_METRICS,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Run power + TOST analysis across all variants vs baseline_variant."""
    runs = benchmarks.get("runs", {})
    if baseline_variant not in runs:
        raise KeyError(f"Baseline variant '{baseline_variant}' not found in runs: {list(runs)}")

    other_variants = [v for v in runs.keys() if v != baseline_variant]
    comparisons: List[Dict[str, Any]] = []

    for metric in metrics:
        base_vals = np.array(
            [float(r[metric]) for r in runs[baseline_variant] if metric in r], dtype=float
        )
        if len(base_vals) < 2:
            continue
        base_mean = float(np.mean(base_vals))
        base_sd = float(np.std(base_vals, ddof=1))

        for variant in other_variants:
            var_vals = np.array(
                [float(r[metric]) for r in runs[variant] if metric in r], dtype=float
            )
            if len(var_vals) < 2:
                continue

            var_mean = float(np.mean(var_vals))
            var_sd = float(np.std(var_vals, ddof=1))
            n1, n2 = len(var_vals), len(base_vals)
            pooled_var = ((n1 - 1) * (var_sd ** 2) + (n2 - 1) * (base_sd ** 2)) / max(n1 + n2 - 2, 1)
            pooled_sd = math.sqrt(max(pooled_var, 0.0))

            diff = var_mean - base_mean
            cohens_d = float(diff / pooled_sd) if pooled_sd > 1.0e-15 else 0.0
            j_corr = 1.0 - (3.0 / max(4 * (n1 + n2) - 9, 1))
            hedges_g = float(cohens_d * j_corr)
            cdelta = cliffs_delta(var_vals, base_vals)

            _, p_welch = stats.ttest_ind(var_vals, base_vals, equal_var=False)
            _, p_mwu = stats.mannwhitneyu(var_vals, base_vals, alternative="two-sided")

            power_05, mde_80 = posthoc_two_sample_power(abs(cohens_d), n1, n2, alpha=alpha)

            tost_results: Dict[str, Any] = {}
            for d_margin in (0.2, 0.5, 0.8):
                bound = d_margin * pooled_sd
                tost_results[f"smd_{d_margin:.1f}"] = welch_tost(
                    var_vals, base_vals, low_bound=-bound, high_bound=bound, alpha=alpha
                )
            if abs(base_mean) > 1.0e-12:
                for rel in (0.05, 0.10):
                    bound = rel * abs(base_mean)
                    tost_results[f"rel_{int(rel * 100)}pct"] = welch_tost(
                        var_vals, base_vals, low_bound=-bound, high_bound=bound, alpha=alpha
                    )

            comparisons.append(
                {
                    "metric": metric,
                    "variant": variant,
                    "baseline": baseline_variant,
                    "n_variant": int(n1),
                    "n_baseline": int(n2),
                    "mean_variant": var_mean,
                    "sd_variant": var_sd,
                    "mean_baseline": base_mean,
                    "sd_baseline": base_sd,
                    "mean_diff": float(diff),
                    "cohens_d": cohens_d,
                    "hedges_g": hedges_g,
                    "cliffs_delta": cdelta,
                    "welch_t_p": float(p_welch),
                    "mwu_p": float(p_mwu),
                    "posthoc_power_alpha05": float(power_05),
                    "mde_cohens_d_80pct_power": float(mde_80),
                    "tost": tost_results,
                }
            )

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **_git_meta(),
        "source_benchmark_commit": benchmarks.get("git_commit", "unknown"),
        "source_benchmark_dirty": benchmarks.get("git_dirty", True),
        "alpha": float(alpha),
        "baseline_variant": baseline_variant,
        "comparisons": comparisons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--baseline", type=str, default="full_milcy")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)

    benchmarks = json.loads(args.input.read_text(encoding="utf-8"))
    report = analyze_benchmarks(benchmarks, baseline_variant=args.baseline, alpha=args.alpha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[+] Wrote {args.output} ({len(report['comparisons'])} comparisons)")
    for c in report["comparisons"]:
        t05 = c["tost"]["smd_0.5"]
        t10 = c["tost"].get("rel_10pct", {})
        print(
            f"    [{c['metric']}] {c['variant']} vs {c['baseline']}: "
            f"d={c['cohens_d']:+.2f}, power={c['posthoc_power_alpha05']:.2f}, "
            f"MDE80={c['mde_cohens_d_80pct_power']:.2f}, "
            f"TOST(0.5SD) p={t05['p_tost']:.3f} ({'EQ' if t05['equivalent_at_alpha'] else 'NEQ'}), "
            f"TOST(±10%) p={t10.get('p_tost', float('nan')):.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
