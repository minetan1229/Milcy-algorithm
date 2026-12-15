"""Evaluate in-simulation correlation between composite score and physical flight metrics.

Addresses peer-review item 1-2: reports Spearman rho (and Pearson r) with 95%
bootstrap confidence intervals between `FlightBenchmarkResult.composite_score`
and physical in-sim observables (glide distance D [m], flight duration t [s],
and effective L/D) across a deterministic ensemble of A4 origami airframes.

Usage:
    python tools/eval_composite_metric_correlation.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.mutation import mutate_parametric_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "data" / "composite_metric_correlation.json"
DEFAULT_OUT_FIG = REPO_ROOT / "docs" / "figures" / "fig10_composite_metric_correlation"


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


def _bootstrap_spearman(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    n = len(xa)
    if n < 3 or np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return {
            "n": int(n),
            "spearman_rho": float("nan"),
            "spearman_p": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "pearson_r": float("nan"),
            "pearson_p": float("nan"),
        }
    rho, p_val = stats.spearmanr(xa, ya)
    r_val, r_p = stats.pearsonr(xa, ya)
    rng = np.random.default_rng(seed)
    boot_rhos: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = xa[idx]
        yb = ya[idx]
        if np.std(xb) == 0.0 or np.std(yb) == 0.0:
            continue
        br, _ = stats.spearmanr(xb, yb)
        if math.isfinite(float(br)):
            boot_rhos.append(float(br))
    if boot_rhos:
        ci_lo = float(np.percentile(boot_rhos, 2.5))
        ci_hi = float(np.percentile(boot_rhos, 97.5))
    else:
        ci_lo, ci_hi = float("nan"), float("nan")
    return {
        "n": int(n),
        "spearman_rho": float(rho),
        "spearman_p": float(p_val),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "pearson_r": float(r_val),
        "pearson_p": float(r_p),
    }


def _reference_configs() -> List[Tuple[str, ParametricOrigamiConfig]]:
    base = ParametricOrigamiConfig()
    return [("default_a4_baseline", base)]


def sample_and_evaluate(
    *,
    n_target: int = 48,
    seed: int = 2026,
    duration_s: float = 5.0,
    strict_v2: bool = False,
) -> Dict[str, Any]:
    """Sample deterministic A4 origami airframes and correlate composite score vs D, t, L/D."""
    rng = random.Random(seed)
    adapter = OrigamiAdapter()
    benchmark = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu")

    records: List[Dict[str, Any]] = []
    seeds_queue: List[Tuple[str, ParametricOrigamiConfig]] = list(_reference_configs())
    parent_pool: List[ParametricOrigamiConfig] = [cfg for _, cfg in seeds_queue]

    attempts = 0
    max_attempts = max(n_target * 12, 120)
    while len(records) < n_target and attempts < max_attempts:
        attempts += 1
        if seeds_queue:
            cid, cfg = seeds_queue.pop(0)
        else:
            parent = rng.choice(parent_pool)
            cfg = mutate_parametric_config(parent, rng=rng, strict_v2=strict_v2)
            cid = f"sample_{attempts:03d}"

        try:
            cand = adapter.compile_candidate(cfg, candidate_id=cid)
        except Exception:
            continue
        ok, _ = validate_tier0(cand, strict_v2=strict_v2)
        if not ok:
            continue
        try:
            res = benchmark.evaluate(cand)
        except Exception:
            continue
        if not res.valid:
            continue

        mean_dist = 0.5 * (float(res.low_speed.distance_m) + float(res.mid_speed.distance_m))
        mean_time = 0.5 * (float(res.low_speed.flight_time_s) + float(res.mid_speed.flight_time_s))
        mean_ld = 0.5 * (float(res.low_speed.max_ld_ratio) + float(res.mid_speed.max_ld_ratio))
        records.append(
            {
                "candidate_id": cid,
                "composite_score": float(res.composite_score),
                "mean_distance_m": mean_dist,
                "mean_flight_time_s": mean_time,
                "mean_max_ld_ratio": mean_ld,
                "low_distance_m": float(res.low_speed.distance_m),
                "mid_distance_m": float(res.mid_speed.distance_m),
                "low_flight_time_s": float(res.low_speed.flight_time_s),
                "mid_flight_time_s": float(res.mid_speed.flight_time_s),
                "low_stability": float(res.low_speed.stability),
                "mid_stability": float(res.mid_speed.stability),
            }
        )
        parent_pool.append(cfg)

    scores = [r["composite_score"] for r in records]
    dists = [r["mean_distance_m"] for r in records]
    times = [r["mean_flight_time_s"] for r in records]
    lds = [r["mean_max_ld_ratio"] for r in records]

    correlations = {
        "composite_vs_mean_distance_m": _bootstrap_spearman(scores, dists, seed=seed + 1),
        "composite_vs_mean_flight_time_s": _bootstrap_spearman(scores, times, seed=seed + 2),
        "composite_vs_mean_max_ld_ratio": _bootstrap_spearman(scores, lds, seed=seed + 3),
        "composite_vs_low_distance_m": _bootstrap_spearman(
            scores, [r["low_distance_m"] for r in records], seed=seed + 4
        ),
        "composite_vs_mid_distance_m": _bootstrap_spearman(
            scores, [r["mid_distance_m"] for r in records], seed=seed + 5
        ),
    }

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **_git_meta(),
        "config": {
            "n_target": int(n_target),
            "n_evaluated": len(records),
            "attempts": int(attempts),
            "seed": int(seed),
            "duration_s": float(duration_s),
            "strict_v2": bool(strict_v2),
        },
        "correlations": correlations,
        "records": records,
    }


def render_correlation_figure(report: Dict[str, Any], out_stem: Path) -> Tuple[Path, Path]:
    """Render 2-panel scatter figure: Composite Score vs Distance D and Flight Time t."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = report["records"]
    scores = np.array([r["composite_score"] for r in records], dtype=float)
    dists = np.array([r["mean_distance_m"] for r in records], dtype=float)
    times = np.array([r["mean_flight_time_s"] for r in records], dtype=float)
    lds = np.array([r["mean_max_ld_ratio"] for r in records], dtype=float)

    c_d = report["correlations"]["composite_vs_mean_distance_m"]
    c_t = report["correlations"]["composite_vs_mean_flight_time_s"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
    for ax, y, ylabel, c_info, title in [
        (
            axes[0],
            dists,
            "Mean Glide Distance D (m)",
            c_d,
            "Composite Score vs. Glide Distance D",
        ),
        (
            axes[1],
            times,
            "Mean Flight Time t (s)",
            c_t,
            "Composite Score vs. Flight Time t",
        ),
    ]:
        sc = ax.scatter(
            scores,
            y,
            c=lds,
            cmap="viridis",
            s=42,
            alpha=0.88,
            edgecolors="#1e293b",
            linewidths=0.5,
        )
        ax.set_xlabel("Composite Score (dimensionless)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        txt = (
            f"n = {c_info['n']}\n"
            f"Spearman ρ = {c_info['spearman_rho']:.3f}\n"
            f"95% CI [{c_info['ci95_low']:.3f}, {c_info['ci95_high']:.3f}]\n"
            f"p = {c_info['spearman_p']:.2e}"
        )
        ax.text(
            0.04,
            0.95,
            txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Mean Max L/D", fontsize=8.5)

    fig.suptitle(
        "In-Simulation Correspondence: Composite Objective vs. Physical Flight Observables",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_stem.with_suffix(".png")
    svg_path = out_stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=200, facecolor="#ffffff")
    fig.savefig(svg_path, facecolor="#ffffff")
    plt.close(fig)
    return png_path, svg_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-samples", type=int, default=48)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--strict-v2", action="store_true")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-fig-stem", type=Path, default=DEFAULT_OUT_FIG)
    args = parser.parse_args(argv)

    report = sample_and_evaluate(
        n_target=args.n_samples,
        seed=args.seed,
        duration_s=args.duration_s,
        strict_v2=args.strict_v2,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    png_p, svg_p = render_correlation_figure(report, args.out_fig_stem)
    print(f"[+] Wrote {args.out_json} (n={report['config']['n_evaluated']})")
    print(f"[+] Wrote {png_p} and {svg_p}")
    for k, v in report["correlations"].items():
        print(
            f"    {k}: rho={v['spearman_rho']:.3f} "
            f"[{v['ci95_low']:.3f}, {v['ci95_high']:.3f}] (p={v['spearman_p']:.2e})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
