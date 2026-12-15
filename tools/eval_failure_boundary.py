"""Failure-boundary sensitivity analysis for hand-fold tolerance & humidity stiffness loss (Paper Review 9-1)."""

from __future__ import annotations

import copy
import json
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from typing import Any, Dict, List

import numpy as np

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.origami.adapter import OrigamiAdapter
from tools.run_paper_benchmarks import reference_hand_designs

REPO_ROOT = Path(__file__).resolve().parents[1]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_failure_boundary_analysis(n_samples: int = 12, seed: int = 42) -> Dict[str, Any]:
    """Sweep hand-fold angular tolerance and moisture-induced paper modulus degradation."""
    rng = np.random.default_rng(seed)
    adapter_nom = OrigamiAdapter(strict_v2=True)
    adapter_pert = OrigamiAdapter(strict_v2=False)
    bench = DeterministicFlightBenchmark(duration_s=6.0, dt=0.002)
    refs = reference_hand_designs()

    fold_sigmas_deg = [0.0, 1.0, 2.0, 3.0, 5.0]
    fold_results: List[Dict[str, Any]] = []
    for sigma in fold_sigmas_deg:
        scores: List[float] = []
        dists: List[float] = []
        crash_free = 0
        total = 0
        for name, base_cfg in refs.items():
            for _ in range(n_samples):
                total += 1
                cfg = copy.deepcopy(base_cfg)
                if sigma > 0.0:
                    de_l = float(rng.normal(0.0, sigma))
                    de_r = float(rng.normal(0.0, sigma))
                    dd = float(rng.normal(0.0, 0.5 * sigma))
                    cfg = replace(
                        cfg,
                        wing=replace(
                            cfg.wing,
                            elevon_left_deg=float(np.clip(cfg.wing.elevon_left_deg + de_l, -15.0, 15.0)),
                            elevon_right_deg=float(np.clip(cfg.wing.elevon_right_deg + de_r, -15.0, 15.0)),
                            dihedral_deg=float(np.clip(cfg.wing.dihedral_deg + dd, 0.0, 25.0)),
                        ),
                    )
                cand = (adapter_nom if sigma == 0.0 else adapter_pert).compile_candidate(cfg, candidate_id=f"{name}_s{sigma:.1f}")
                res = bench.evaluate(cand)
                scores.append(float(res.composite_score))
                dists.append(0.5 * (float(res.low_speed.distance_m) + float(res.mid_speed.distance_m)))
                if (not res.low_speed.crashed) and (not res.mid_speed.crashed) and (not res.low_speed.diverged) and (not res.mid_speed.diverged):
                    crash_free += 1
        fold_results.append({
            "elevon_sigma_deg": sigma,
            "dihedral_sigma_deg": 0.5 * sigma,
            "n_trials": total,
            "crash_free_rate": round(crash_free / max(total, 1), 4),
            "mean_composite": round(float(np.mean(scores)), 4),
            "std_composite": round(float(np.std(scores)), 4),
            "mean_distance_m": round(float(np.mean(dists)), 3),
        })

    # Moisture-induced stiffness degradation sweep (effective paper gsm proxy for bending EI scaling)
    # Since EI ~ E * t^3 and t ~ gsm, scaling E by factor f in {1.0, 0.85, 0.70, 0.50} maps to tip_ratio / f
    stiffness_factors = [1.0, 0.85, 0.70, 0.50]
    stiffness_results: List[Dict[str, Any]] = []
    base_tip_ratios = []
    for name, cfg in refs.items():
        cand = adapter_nom.compile_candidate(cfg, candidate_id=name)
        polar = bench.build_polar(cand, speed_mps=8.0)
        flex = bench.compute_aeroelastic_flex(cand, polar)
        base_tip_ratios.append(float(flex[0] if isinstance(flex, tuple) else flex.get("tip_ratio", 0.0)))
    for fac in stiffness_factors:
        scaled = [r / fac for r in base_tip_ratios]
        pass_rate = sum(1 for r in scaled if r <= 0.60) / max(len(scaled), 1)
        stiffness_results.append({
            "modulus_retention_ratio": fac,
            "mean_tip_ratio_est": round(float(np.mean(scaled)), 4),
            "max_tip_ratio_est": round(float(np.max(scaled)), 4),
            "buckling_gate_pass_rate": round(pass_rate, 4),
        })

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_head(),
        "seed": seed,
        "n_samples_per_design": n_samples,
        "reference_designs": list(refs.keys()),
        "hand_fold_tolerance_sweep": fold_results,
        "moisture_stiffness_sweep": stiffness_results,
    }


def main() -> None:
    out_path = REPO_ROOT / "docs" / "data" / "failure_boundary_report.json"
    rep = run_failure_boundary_analysis()
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
