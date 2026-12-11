#!/usr/bin/env python3
"""±50% One-at-a-Time (OAT) sensitivity analysis of Milcy objective function constants.

Perturbs the 7 key constants in `EvaluationMetric.deterministic_score` (milcy/interfaces.py)
and `DeterministicFlightBenchmark.perturbation_weight` (milcy/aero/benchmark.py) by -50%
and +50% across a representative fleet of 15 Tier-0-valid airframes (3 hand-designed
reference airframes + 12 perturbed/sampled candidates), measuring score shifts and
rank-order stability (Spearman rho and Kendall tau).

Outputs JSON report (default: docs/data/objective_sensitivity.json).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from milcy.aero.benchmark import DeterministicFlightBenchmark, _summary_to_metric
from milcy.cfd.calibration import load_calibration_profile
from milcy.interfaces import EvaluationMetric
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools.run_paper_benchmarks import reference_hand_designs


BASELINE_CONSTANTS: Dict[str, Dict[str, Any]] = {
    "roll_threshold_deg": {
        "baseline": 45.0,
        "unit": "deg",
        "label": "Roll Threshold (45 deg)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "roll_decay_deg": {
        "baseline": 30.0,
        "unit": "deg",
        "label": "Roll Decay Scale (30 deg)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "skim_threshold": {
        "baseline": 0.15,
        "unit": "ratio",
        "label": "Ground-Skim Threshold (0.15)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "speed_ref_mps": {
        "baseline": 2.0,
        "unit": "m/s",
        "label": "Mean Speed Reference (2.0 m/s)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "ld_max_cap": {
        "baseline": 40.0,
        "unit": "L/D",
        "label": "Aerodynamic L/D Cap (40)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "eff_ld_cap": {
        "baseline": 25.0,
        "unit": "L/D",
        "label": "Effective L/D Cap (25)",
        "location": "milcy/interfaces.py:EvaluationMetric.deterministic_score",
    },
    "perturbation_weight": {
        "baseline": 0.25,
        "unit": "weight",
        "label": "Perturbation Weight (0.25)",
        "location": "milcy/aero/benchmark.py:DeterministicFlightBenchmark",
    },
}


def _get_git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=_REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "unknown"
        )
    except Exception:
        return "unknown"


def _parameterized_deterministic_score(m: EvaluationMetric, params: Dict[str, float]) -> float:
    """Exact replica of EvaluationMetric.deterministic_score with parameterized constants."""
    if m.diverged or m.crashed or m.flight_time_s <= 0.0 or m.distance_m <= 0.0:
        return 0.0
    v_max_windless = math.sqrt(float(m.speed_mps) ** 2 + 2.0 * 9.80665 * float(m.launch_altitude_m)) + 0.5
    if (float(m.distance_m) / float(m.flight_time_s)) > v_max_windless:
        return 0.0

    ld_clamped = max(0.0, min(float(m.max_ld_ratio), float(params["ld_max_cap"])))
    h_energy = max(0.25, float(m.launch_altitude_m)) + (max(0.0, float(m.speed_mps)) ** 2) / (2.0 * 9.80665)
    eff_ld = max(0.0, min(ld_clamped, float(m.distance_m) / h_energy, float(params["eff_ld_cap"])))
    glide_clamped = max(0.0, min(float(m.steady_glide_fraction), 1.0))
    stability_clamped = max(0.0, min(float(m.stability), 1.0))

    mean_speed = float(m.distance_m) / max(0.1, float(m.flight_time_s))
    speed_factor = max(0.0, min(1.0, mean_speed / max(1e-9, float(params["speed_ref_mps"]))))

    bounces = max(0, int(m.bounce_count))
    bounce_penalty = 1.0 / (1.0 + 2.0 * bounces)

    excess_roll = max(0.0, abs(float(m.max_abs_roll_deg)) - float(params["roll_threshold_deg"]))
    attitude_penalty = math.exp(-excess_roll / max(1e-9, float(params["roll_decay_deg"])))

    skim = max(0.0, min(1.0, float(m.ground_skim_fraction)))
    skim_penalty = math.exp(-3.0 * max(0.0, skim - float(params["skim_threshold"])))
    timeout_penalty = 0.85 if m.status == "timeout" else 1.0

    return float(
        float(m.flight_time_s)
        * math.sqrt(eff_ld)
        * glide_clamped
        * stability_clamped
        * speed_factor
        * bounce_penalty
        * attitude_penalty
        * skim_penalty
        * timeout_penalty
    )


def _compute_composite(rec: Dict[str, Any], params: Dict[str, float]) -> float:
    low_s = _parameterized_deterministic_score(rec["low_m"], params)
    mid_s = _parameterized_deterministic_score(rec["mid_m"], params)
    nominal = 0.5 * (low_s + mid_s)
    pert_scores = [_parameterized_deterministic_score(pm, params) for pm in rec["pert_ms"]]
    worst_pert = min(pert_scores) if pert_scores else nominal
    w = float(params["perturbation_weight"])
    return float(((1.0 - w) * nominal + w * worst_pert) * rec["stiffness_factor"] * rec["static_stability_factor"])


def _build_fleet(
    adapter: OrigamiAdapter,
    bench: DeterministicFlightBenchmark,
    n_extra: int = 12,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Collect 3 reference designs + n_extra valid perturbed candidates with full 6DoF summaries."""
    rng = np.random.default_rng(seed)
    refs = reference_hand_designs()
    ref_list = list(refs.items())

    fleet_records: List[Dict[str, Any]] = []

    def _eval_and_record(cand_id: str, cfg: Any, source: str) -> bool:
        cand = adapter.compile_candidate(cfg, candidate_id=cand_id)
        ok, _ = validate_tier0(cand)
        if not ok:
            return False

        captured: List[Any] = []
        orig_sim_batch = bench.sim.simulate_batch

        def _wrapped_sim_batch(*args: Any, **kwargs: Any) -> Any:
            out = orig_sim_batch(*args, **kwargs)
            captured.extend(out)
            return out

        bench.sim.simulate_batch = _wrapped_sim_batch  # type: ignore[method-assign]
        try:
            res = bench.evaluate_candidate(cand)
        finally:
            bench.sim.simulate_batch = orig_sim_batch  # type: ignore[method-assign]

        if not res.valid or len(captured) < 5:
            return False

        vlm_meta = cand.metadata.get("vlm_polar", {})
        low_m = _summary_to_metric(bench.LOW_SPEED_MPS, captured[0])
        mid_m = _summary_to_metric(bench.MID_SPEED_MPS, captured[1])
        pert_ms = [
            _summary_to_metric(bench.LOW_SPEED_MPS, captured[2]),
            _summary_to_metric(bench.MID_SPEED_MPS, captured[3]),
            _summary_to_metric(bench.MID_SPEED_MPS, captured[4]),
        ]
        fleet_records.append(
            {
                "id": cand_id,
                "source": source,
                "live_composite_score": float(res.composite_score),
                "low_m": low_m,
                "mid_m": mid_m,
                "pert_ms": pert_ms,
                "stiffness_factor": float(vlm_meta.get("stiffness_factor", 1.0)),
                "static_stability_factor": float(vlm_meta.get("static_stability_factor", 1.0)),
                "low_distance_m": float(res.low_speed.distance_m),
                "mid_distance_m": float(res.mid_speed.distance_m),
                "max_roll_deg": float(max(abs(low_m.max_abs_roll_deg), abs(mid_m.max_abs_roll_deg))),
                "max_skim_ratio": float(max(low_m.ground_skim_fraction, mid_m.ground_skim_fraction)),
            }
        )
        return True

    # 1. Canonical reference hand designs
    for name, cfg in ref_list:
        if not _eval_and_record(name, cfg, source="reference"):
            raise RuntimeError(f"Reference design '{name}' failed evaluation")

    # 2. Diverse perturbed candidates sampled around reference designs
    attempts = 0
    added = 0
    while added < n_extra and attempts < 400:
        attempts += 1
        base_name, base_cfg = ref_list[int(rng.integers(0, len(ref_list)))]
        elev = float(np.clip(base_cfg.wing.elevon_left_deg + rng.normal(0.0, 3.0), -10.0, 12.0))
        cand_cfg = replace(
            base_cfg,
            nose=replace(
                base_cfg.nose,
                taper_ratio=float(np.clip(base_cfg.nose.taper_ratio + rng.normal(0.0, 0.08), 0.35, 0.85)),
                nose_length_ratio=float(np.clip(base_cfg.nose.nose_length_ratio + rng.normal(0.0, 0.05), 0.18, 0.45)),
            ),
            keel=replace(
                base_cfg.keel,
                keel_depth_ratio=float(np.clip(base_cfg.keel.keel_depth_ratio + rng.normal(0.0, 0.025), 0.05, 0.20)),
            ),
            wing=replace(
                base_cfg.wing,
                wingspan_ratio=float(np.clip(base_cfg.wing.wingspan_ratio + rng.normal(0.0, 0.08), 0.45, 0.90)),
                dihedral_deg=float(np.clip(base_cfg.wing.dihedral_deg + rng.normal(0.0, 6.0), -5.0, 20.0)),
                elevon_left_deg=elev,
                elevon_right_deg=elev,
                winglet_angle_deg=float(np.clip(base_cfg.wing.winglet_angle_deg + rng.normal(0.0, 15.0), 0.0, 80.0)),
            ),
        )
        cand_id = f"cand_{added + 1:02d}_{base_name.replace('ref_', '')}"
        if _eval_and_record(cand_id, cand_cfg, source=f"perturbed:{base_name}"):
            added += 1

    if added < n_extra:
        raise RuntimeError(f"Only generated {added}/{n_extra} valid candidates after {attempts} attempts")
    return fleet_records


def _ranks_desc(scores: Sequence[float]) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    ranks = [0] * len(scores)
    for r, idx in enumerate(order, start=1):
        ranks[idx] = r
    return ranks


def run_objective_sensitivity(n_extra: int = 12, seed: int = 42, duration_s: float = 6.0) -> Dict[str, Any]:
    adapter = OrigamiAdapter()
    cal_prof = load_calibration_profile()
    bench = DeterministicFlightBenchmark(
        duration_s=duration_s,
        dt=0.002,
        device="cpu",
        perturbation_weight=0.25,
    )

    fleet = _build_fleet(adapter, bench, n_extra=n_extra, seed=seed)

    base_params = {k: float(v["baseline"]) for k, v in BASELINE_CONSTANTS.items()}
    base_scores = [_compute_composite(rec, base_params) for rec in fleet]

    # Verify exact parity with live DeterministicFlightBenchmark.evaluate_candidate
    max_parity_err = max(abs(b - rec["live_composite_score"]) for b, rec in zip(base_scores, fleet))
    if max_parity_err > 1e-9:
        raise AssertionError(f"Baseline recomputation parity error too large: {max_parity_err}")

    base_ranks = _ranks_desc(base_scores)
    base_top1 = int(np.argmax(base_scores))
    base_top3 = set(np.argsort(base_scores)[-3:].tolist())

    sensitivity_results: Dict[str, Any] = {}
    for param_name, meta in BASELINE_CONSTANTS.items():
        base_val = float(meta["baseline"])
        pert_entries: Dict[str, Any] = {}
        for tag, factor in [("-50%", 0.5), ("+50%", 1.5)]:
            mod_params = dict(base_params)
            mod_val = base_val * factor
            mod_params[param_name] = mod_val
            mod_scores = [_compute_composite(rec, mod_params) for rec in fleet]
            mod_ranks = _ranks_desc(mod_scores)

            rho, rho_p = spearmanr(base_scores, mod_scores)
            tau, tau_p = kendalltau(base_scores, mod_scores)

            abs_diffs = [abs(m - b) for m, b in zip(mod_scores, base_scores)]
            rel_diffs_pct = [
                (abs(m - b) / max(1e-9, abs(b))) * 100.0 for m, b in zip(mod_scores, base_scores)
            ]
            max_rank_shift = max(abs(mr - br) for mr, br in zip(mod_ranks, base_ranks))
            mod_top1 = int(np.argmax(mod_scores))
            mod_top3 = set(np.argsort(mod_scores)[-3:].tolist())

            pert_entries[tag] = {
                "factor": factor,
                "value": round(mod_val, 6),
                "spearman_rho": round(float(rho), 6),
                "spearman_p": float(rho_p),
                "kendall_tau": round(float(tau), 6),
                "kendall_p": float(tau_p),
                "mean_abs_score_diff": round(float(np.mean(abs_diffs)), 6),
                "max_abs_score_diff": round(float(np.max(abs_diffs)), 6),
                "mean_rel_score_diff_pct": round(float(np.mean(rel_diffs_pct)), 4),
                "max_rank_shift": int(max_rank_shift),
                "top1_preserved": bool(mod_top1 == base_top1),
                "top3_overlap": int(len(base_top3.intersection(mod_top3))),
                "scores": [round(float(s), 6) for s in mod_scores],
                "ranks": mod_ranks,
            }

        sensitivity_results[param_name] = {
            "label": meta["label"],
            "unit": meta["unit"],
            "baseline_value": base_val,
            "location": meta["location"],
            "perturbations": pert_entries,
        }

    all_rhos = [
        entry["spearman_rho"]
        for pdata in sensitivity_results.values()
        for entry in pdata["perturbations"].values()
    ]
    all_taus = [
        entry["kendall_tau"]
        for pdata in sensitivity_results.values()
        for entry in pdata["perturbations"].values()
    ]

    fleet_summary = [
        {
            "id": rec["id"],
            "source": rec["source"],
            "baseline_score": round(base_scores[i], 6),
            "baseline_rank": base_ranks[i],
            "low_distance_m": round(rec["low_distance_m"], 4),
            "mid_distance_m": round(rec["mid_distance_m"], 4),
            "max_roll_deg": round(rec["max_roll_deg"], 3),
            "max_skim_ratio": round(rec["max_skim_ratio"], 4),
        }
        for i, rec in enumerate(fleet)
    ]

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "cfd_calibration_version": str(getattr(cal_prof, "version", "unknown")),
        "seed": int(seed),
        "fleet_size": len(fleet),
        "baseline_parity_max_error": float(max_parity_err),
        "overall_summary": {
            "min_spearman_rho": round(float(min(all_rhos)), 6),
            "median_spearman_rho": round(float(np.median(all_rhos)), 6),
            "min_kendall_tau": round(float(min(all_taus)), 6),
            "median_kendall_tau": round(float(np.median(all_taus)), 6),
            "all_rho_ge_0_95": bool(min(all_rhos) >= 0.95),
            "all_top1_preserved": bool(
                all(
                    e["top1_preserved"]
                    for pdata in sensitivity_results.values()
                    for e in pdata["perturbations"].values()
                )
            ),
        },
        "fleet": fleet_summary,
        "parameters": sensitivity_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ±50% OAT sensitivity analysis on Milcy objective constants")
    parser.add_argument("--n-extra", type=int, default=12, help="Number of perturbed candidates beyond 3 references")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for candidate sampling")
    parser.add_argument("--duration-s", type=float, default=6.0, help="6DoF simulation duration")
    parser.add_argument(
        "--output",
        type=str,
        default=str(_REPO_ROOT / "docs" / "data" / "objective_sensitivity.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    report = run_objective_sensitivity(n_extra=args.n_extra, seed=args.seed, duration_s=args.duration_s)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Saved objective sensitivity report to {out_path} (fleet={report['fleet_size']}, parity_err={report['baseline_parity_max_error']:.2e})")
    for pname, pdata in report["parameters"].items():
        m50 = pdata["perturbations"]["-50%"]
        p50 = pdata["perturbations"]["+50%"]
        print(
            f"  {pname:22s}: -50% rho={m50['spearman_rho']:.4f}, tau={m50['kendall_tau']:.4f}, "
            f"dScore={m50['mean_rel_score_diff_pct']:5.2f}% | "
            f"+50% rho={p50['spearman_rho']:.4f}, tau={p50['kendall_tau']:.4f}, "
            f"dScore={p50['mean_rel_score_diff_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
