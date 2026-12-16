"""Fair comparison of 8 distinct hand-folded A4 designs with identical Stage 3 trim.

Addresses peer-review item 6-1:
- Expands the hand-designed baseline from 3 to 8 distinct, aeroelastically valid,
  `strict_v2=True`-passing pure-A4 (80 g/m^2, 0.0 g ballast) geometries.
- Evaluates every design under three fair regimes:
  1. Untrimmed baseline (`elevon_deg = 0.0`, `strict_v2 = True`)
  2. Strict-v2-safe dihedral-only trim (`elevon_deg = 0.0` preserved, `strict_v2 = True`)
  3. Full Stage 3 Nelder-Mead trim (`elevon + dihedral`, explicitly recording
     whether the trimmed airframe still satisfies `strict_v2 = True`).

Usage:
    python tools/eval_hand_designs_with_trim.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.interfaces import (
    ParametricKeelSpec,
    ParametricNoseSpec,
    ParametricOrigamiConfig,
    ParametricWingSpec,
)
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from milcy.trim.nelder_mead import NelderMeadTrimOptimizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "data" / "hand_designs_trimmed_benchmark.json"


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


def build_hand_design_suite() -> List[Tuple[str, str, ParametricOrigamiConfig]]:
    """Return 8 distinct pure-A4 80gsm hand-folded designs passing strict_v2 & aeroelastic checks."""
    return [
        (
            "hand_01_classic_dart",
            "Classic narrow-wing dart (4 nose folds, taper 0.55, 45 deg stiffening winglet, 0 deg elevon)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.55, nose_length_ratio=0.28),
                keel=ParametricKeelSpec(keel_depth_ratio=0.09, has_lock_fold=False, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.50, dihedral_deg=4.0, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=45.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_02_balanced_glider",
            "Balanced mid-span glider (4 nose folds, lock fold, 45 deg winglet, 0 deg elevon)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.64, nose_length_ratio=0.28),
                keel=ParametricKeelSpec(keel_depth_ratio=0.08, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.58, dihedral_deg=4.5, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=45.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_03_wide_glider",
            "Wide-span indoor glider (4 nose folds, shallow keel, wingspan 0.62, 50 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.60, nose_length_ratio=0.27),
                keel=ParametricKeelSpec(keel_depth_ratio=0.075, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.62, dihedral_deg=5.0, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=50.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_04_nakamura_lock",
            "Nakamura-lock style heavy-nose glider (4 nose folds, deep lock keel 0.10, 48 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.62, nose_length_ratio=0.30),
                keel=ParametricKeelSpec(keel_depth_ratio=0.10, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.56, dihedral_deg=3.5, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=48.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_05_long_nose_swallow",
            "Long-nose high-speed swallow (4 nose folds, long nose 0.35, 42 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.72, nose_length_ratio=0.35),
                keel=ParametricKeelSpec(keel_depth_ratio=0.09, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.52, dihedral_deg=3.0, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=42.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_06_high_dihedral_trainer",
            "High-dihedral lateral-stability trainer (4 nose folds, dihedral 7.5 deg, 45 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.66, nose_length_ratio=0.29),
                keel=ParametricKeelSpec(keel_depth_ratio=0.09, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.56, dihedral_deg=7.5, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=45.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_07_compact_delta",
            "Compact delta dart (4 nose folds, narrow span 0.44, low dihedral 2.5 deg, 55 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.52, nose_length_ratio=0.26),
                keel=ParametricKeelSpec(keel_depth_ratio=0.085, has_lock_fold=False, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.44, dihedral_deg=2.5, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=55.0, has_winglet=True
                ),
            ),
        ),
        (
            "hand_08_swept_cruiser",
            "Swept-wing mid-AR cruiser (4 nose folds, taper 0.70, lock fold, 50 deg winglet)",
            ParametricOrigamiConfig(
                nose=ParametricNoseSpec(fold_count=4, taper_ratio=0.70, nose_length_ratio=0.31),
                keel=ParametricKeelSpec(keel_depth_ratio=0.085, has_lock_fold=True, keel_layers=4),
                wing=ParametricWingSpec(
                    wingspan_ratio=0.54, dihedral_deg=4.0, elevon_left_deg=0.0, elevon_right_deg=0.0, winglet_angle_deg=50.0, has_winglet=True
                ),
            ),
        ),
    ]


def _dihedral_only_strict_v2_trim(
    cfg: ParametricOrigamiConfig,
    cid: str,
    adapter: OrigamiAdapter,
    benchmark: DeterministicFlightBenchmark,
) -> Dict[str, Any]:
    """Grid-search dihedral_deg in [0, 10] deg while preserving elevon=0 (strict_v2-safe)."""
    best_score = -1.0
    best_dihedral = float(cfg.wing.dihedral_deg)
    best_res = None
    best_strict_ok = False
    for dih in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        cand_cfg = dataclasses.replace(
            cfg,
            wing=dataclasses.replace(cfg.wing, dihedral_deg=float(dih), elevon_left_deg=0.0, elevon_right_deg=0.0),
        )
        cand = adapter.compile_candidate(cand_cfg, candidate_id=f"{cid}_dih{int(dih)}")
        ok_v2, _ = validate_tier0(cand, strict_v2=True)
        if not ok_v2:
            continue
        res = benchmark.evaluate(cand)
        sc = float(res.composite_score) if res.valid else 0.0
        if sc > best_score:
            best_score = sc
            best_dihedral = float(dih)
            best_res = res
            best_strict_ok = ok_v2

    dist = (
        0.5 * (float(best_res.low_speed.distance_m) + float(best_res.mid_speed.distance_m))
        if best_res is not None and best_res.valid
        else 0.0
    )
    return {
        "valid": bool(best_res is not None and best_res.valid),
        "strict_v2_ok": bool(best_strict_ok),
        "composite_score": float(max(0.0, best_score)),
        "mean_distance_m": float(dist),
        "elevon_deg": 0.0,
        "dihedral_deg": float(best_dihedral),
    }


def evaluate_suite(
    *,
    max_iter: int = 15,
    max_restarts: int = 1,
    duration_s: float = 5.0,
) -> Dict[str, Any]:
    """Evaluate all 8 hand designs untrimmed, strict_v2 dihedral-trimmed, and Stage 3 trimmed."""
    adapter = OrigamiAdapter()
    benchmark = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu")
    trimmer = NelderMeadTrimOptimizer(
        adapter=adapter,
        benchmark=benchmark,
        max_iter=max_iter,
        max_restarts=max_restarts,
        high_fidelity=False,
    )

    results: List[Dict[str, Any]] = []
    for cid, desc, cfg in build_hand_design_suite():
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        ok_t0, _ = validate_tier0(cand, strict_v2=False)
        ok_v2_untrimmed, reasons_v2_untrimmed = validate_tier0(cand, strict_v2=True)
        base_res = benchmark.evaluate(cand)

        strict_trim = _dihedral_only_strict_v2_trim(cfg, cid, adapter, benchmark)

        trim_res = trimmer.optimize_trim(cand)
        trimmed_cfg = dataclasses.replace(
            cfg,
            wing=dataclasses.replace(
                cfg.wing,
                elevon_left_deg=float(trim_res.optimal_elevon_deg),
                elevon_right_deg=float(trim_res.optimal_elevon_deg),
                dihedral_deg=float(trim_res.optimal_dihedral_deg),
            ),
        )
        trimmed_cand = adapter.compile_candidate(trimmed_cfg, candidate_id=f"{cid}_trimmed")
        ok_v2_trimmed, reasons_v2_trimmed = validate_tier0(trimmed_cand, strict_v2=True)
        trimmed_bench = benchmark.evaluate(trimmed_cand)

        untrimmed_score = float(base_res.composite_score) if base_res.valid else 0.0
        trimmed_score = float(trimmed_bench.composite_score) if trimmed_bench.valid else 0.0

        untrimmed_dist = (
            0.5 * (float(base_res.low_speed.distance_m) + float(base_res.mid_speed.distance_m))
            if base_res.valid
            else 0.0
        )
        trimmed_dist = (
            0.5 * (float(trimmed_bench.low_speed.distance_m) + float(trimmed_bench.mid_speed.distance_m))
            if trimmed_bench.valid
            else 0.0
        )

        results.append(
            {
                "candidate_id": cid,
                "description": desc,
                "tier0_baseline_ok": bool(ok_t0),
                "tier0_strict_v2_untrimmed_ok": bool(ok_v2_untrimmed),
                "strict_v2_untrimmed_reasons": list(reasons_v2_untrimmed),
                "tier0_strict_v2_trimmed_ok": bool(ok_v2_trimmed),
                "strict_v2_trimmed_reasons": list(reasons_v2_trimmed),
                "untrimmed": {
                    "valid": bool(base_res.valid),
                    "rejection_reason": str(base_res.rejection_reason or ""),
                    "composite_score": untrimmed_score,
                    "mean_distance_m": float(untrimmed_dist),
                    "low_distance_m": float(base_res.low_speed.distance_m),
                    "mid_distance_m": float(base_res.mid_speed.distance_m),
                    "elevon_deg": float(cfg.wing.elevon_left_deg),
                    "dihedral_deg": float(cfg.wing.dihedral_deg),
                },
                "trimmed_strict_v2_dihedral_only": strict_trim,
                "trimmed_stage3_unconstrained": {
                    "valid": bool(trimmed_bench.valid),
                    "strict_v2_ok": bool(ok_v2_trimmed),
                    "composite_score": trimmed_score,
                    "mean_distance_m": float(trimmed_dist),
                    "low_distance_m": float(trimmed_bench.low_speed.distance_m),
                    "mid_distance_m": float(trimmed_bench.mid_speed.distance_m),
                    "elevon_deg": float(trim_res.optimal_elevon_deg),
                    "dihedral_deg": float(trim_res.optimal_dihedral_deg),
                    "trim_iterations": int(trim_res.iterations),
                    "trim_converged": bool(trim_res.converged),
                },
                "delta_strict_v2_trim_score": float(strict_trim["composite_score"] - untrimmed_score),
                "delta_stage3_unconstrained_score": float(trimmed_score - untrimmed_score),
                "delta_stage3_unconstrained_distance_m": float(trimmed_dist - untrimmed_dist),
            }
        )

    best_untrimmed = max(results, key=lambda r: r["untrimmed"]["composite_score"])
    best_strict_trim = max(results, key=lambda r: r["trimmed_strict_v2_dihedral_only"]["composite_score"])
    best_trimmed = max(results, key=lambda r: r["trimmed_stage3_unconstrained"]["composite_score"])

    return {
        "schema_version": "1.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **_git_meta(),
        "config": {
            "n_designs": len(results),
            "trim_max_iter": int(max_iter),
            "trim_max_restarts": int(max_restarts),
            "duration_s": float(duration_s),
        },
        "summary": {
            "n_strict_v2_untrimmed_passing": int(sum(r["tier0_strict_v2_untrimmed_ok"] for r in results)),
            "n_flying_untrimmed": int(sum(r["untrimmed"]["valid"] for r in results)),
            "n_flying_strict_v2_trimmed": int(
                sum(r["trimmed_strict_v2_dihedral_only"]["valid"] and r["trimmed_strict_v2_dihedral_only"]["strict_v2_ok"] for r in results)
            ),
            "n_strict_v2_stage3_unconstrained_passing": int(sum(r["tier0_strict_v2_trimmed_ok"] for r in results)),
            "best_untrimmed_id": best_untrimmed["candidate_id"],
            "best_untrimmed_score": best_untrimmed["untrimmed"]["composite_score"],
            "best_strict_v2_trimmed_id": best_strict_trim["candidate_id"],
            "best_strict_v2_trimmed_score": best_strict_trim["trimmed_strict_v2_dihedral_only"]["composite_score"],
            "best_stage3_unconstrained_id": best_trimmed["candidate_id"],
            "best_stage3_unconstrained_score": best_trimmed["trimmed_stage3_unconstrained"]["composite_score"],
            "n_improved_by_stage3_trim": int(sum(r["delta_stage3_unconstrained_score"] > 1e-6 for r in results)),
        },
        "designs": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--max-restarts", type=int, default=1)
    parser.add_argument("--duration-s", type=float, default=5.0)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args(argv)

    report = evaluate_suite(
        max_iter=args.max_iter,
        max_restarts=args.max_restarts,
        duration_s=args.duration_s,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    s = report["summary"]
    print(
        f"[+] Wrote {args.out_json} (n={report['config']['n_designs']}, "
        f"flying_untrimmed={s['n_flying_untrimmed']}/8, "
        f"strict_v2_trimmed_flying={s['n_flying_strict_v2_trimmed']}/8, "
        f"stage3_unconstrained_strict_v2_ok={s['n_strict_v2_stage3_unconstrained_passing']}/8)"
    )
    for r in report["designs"]:
        print(
            f"    {r['candidate_id']:29s} | untrimmed={r['untrimmed']['composite_score']:.4f} | "
            f"strict_dih={r['trimmed_strict_v2_dihedral_only']['composite_score']:.4f} | "
            f"stage3={r['trimmed_stage3_unconstrained']['composite_score']:.4f} "
            f"(strict_v2_after={r['tier0_strict_v2_trimmed_ok']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
