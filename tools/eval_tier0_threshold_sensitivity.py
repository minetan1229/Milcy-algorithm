"""Sweep Tier 0 origami validation thresholds (_TIER0_LAYER_ALPHA x angle_tol_deg).

Addresses peer-review item 3-3: quantifies acceptance rate and rejection-reason
sensitivity across `_TIER0_LAYER_ALPHA in {0.0, 0.15, 0.30, 0.60}` and
`angle_tol_deg in {0.5, 1.5, 3.0, 5.0}` without modifying `milcy/origami/` source.

Usage:
    python tools/eval_tier0_threshold_sensitivity.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami import adapter as adapter_mod
from milcy.origami import compiler as compiler_mod
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.search.mutation import mutate_parametric_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "data" / "tier0_threshold_sensitivity.json"
DEFAULT_ALPHAS: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.60)
DEFAULT_TOLS_DEG: Tuple[float, ...] = (0.5, 1.5, 3.0, 5.0)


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


@contextlib.contextmanager
def _patched_tier0_thresholds(alpha: float, angle_tol_deg: float) -> Iterator[None]:
    """Temporarily override _TIER0_LAYER_ALPHA and default Kawasaki angle_tol_deg."""
    orig_alpha = adapter_mod._TIER0_LAYER_ALPHA
    orig_km = compiler_mod.check_vertex_kawasaki_maekawa

    def _km_wrapped(
        sector_angles_deg: Sequence[float],
        fold_senses: Sequence[int],
        angle_tol_deg: float = angle_tol_deg,  # noqa: B023
    ):
        return orig_km(sector_angles_deg, fold_senses, angle_tol_deg=angle_tol_deg)

    adapter_mod._TIER0_LAYER_ALPHA = float(alpha)
    compiler_mod.check_vertex_kawasaki_maekawa = _km_wrapped
    try:
        yield
    finally:
        adapter_mod._TIER0_LAYER_ALPHA = orig_alpha
        compiler_mod.check_vertex_kawasaki_maekawa = orig_km


def build_candidate_pool(n_candidates: int = 80, seed: int = 2026) -> List[ParametricOrigamiConfig]:
    """Generate a deterministic pool of A4 origami configurations."""
    rng = random.Random(seed)
    base = ParametricOrigamiConfig()
    pool: List[ParametricOrigamiConfig] = [base]
    while len(pool) < n_candidates:
        parent = rng.choice(pool[: min(len(pool), 12)])
        pool.append(mutate_parametric_config(parent, rng=rng, strict_v2=False))
    return pool


def run_threshold_sweep(
    *,
    n_candidates: int = 80,
    seed: int = 2026,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    angle_tols_deg: Sequence[float] = DEFAULT_TOLS_DEG,
    strict_v2: bool = False,
) -> Dict[str, Any]:
    """Run the 2D grid sweep of (_TIER0_LAYER_ALPHA x angle_tol_deg)."""
    pool = build_candidate_pool(n_candidates=n_candidates, seed=seed)
    adapter = OrigamiAdapter()
    grid: List[Dict[str, Any]] = []

    for alpha in alphas:
        for tol in angle_tols_deg:
            accepted = 0
            compile_errors = 0
            reason_counts: Counter[str] = Counter()
            with _patched_tier0_thresholds(alpha=float(alpha), angle_tol_deg=float(tol)):
                for i, cfg in enumerate(pool):
                    try:
                        cand = adapter.compile_candidate(cfg, candidate_id=f"sweep_{i:03d}")
                    except Exception:
                        compile_errors += 1
                        reason_counts["compile_error"] += 1
                        continue
                    ok, reasons = validate_tier0(cand, strict_v2=strict_v2)
                    if ok:
                        accepted += 1
                    else:
                        for r in reasons:
                            tag = r.split(":")[0].strip() if ":" in r else r[:40]
                            reason_counts[tag] += 1
            grid.append(
                {
                    "layer_alpha": float(alpha),
                    "angle_tol_deg": float(tol),
                    "n_total": len(pool),
                    "n_accepted": int(accepted),
                    "n_compile_errors": int(compile_errors),
                    "acceptance_rate": float(accepted / len(pool)) if pool else 0.0,
                    "top_rejection_reasons": dict(reason_counts.most_common(5)),
                }
            )

    rates = [row["acceptance_rate"] for row in grid]
    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **_git_meta(),
        "config": {
            "n_candidates": int(n_candidates),
            "seed": int(seed),
            "strict_v2": bool(strict_v2),
            "alphas": [float(a) for a in alphas],
            "angle_tols_deg": [float(t) for t in angle_tols_deg],
            "default_alpha": float(adapter_mod._TIER0_LAYER_ALPHA),
            "default_angle_tol_deg": 1.5,
        },
        "summary": {
            "min_acceptance_rate": float(min(rates)) if rates else 0.0,
            "max_acceptance_rate": float(max(rates)) if rates else 0.0,
            "spread": float(max(rates) - min(rates)) if rates else 0.0,
        },
        "grid": grid,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-candidates", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--strict-v2", action="store_true")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args(argv)

    report = run_threshold_sweep(
        n_candidates=args.n_candidates,
        seed=args.seed,
        strict_v2=args.strict_v2,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[+] Wrote {args.out_json}")
    for row in report["grid"]:
        print(
            f"    alpha={row['layer_alpha']:.2f}, tol={row['angle_tol_deg']:.1f}deg -> "
            f"accept={row['n_accepted']}/{row['n_total']} ({row['acceptance_rate']:.1%})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
