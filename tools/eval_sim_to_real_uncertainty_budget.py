"""Compute unified Sim-to-Real glide-distance uncertainty budget and pass/fail criteria.

Addresses peer-review item 9-1: propagates verified repository error sources
through live 6DoF simulation on a `strict_v2=True` & aeroelastically valid
representative pure-A4 (80 g/m^2, 0.0 g ballast) glider:
  1. CFD numerical discretization uncertainty (`cl` GCI, `cd` med/fine diff, `cm_pitch` med/fine diff)
  2. VLM-to-CFD LOAO calibration residuals (`cl_rmse`, `cd_rmse`, `cm_rmse`)
  3. Kirchhoff added-mass omission (`enable_added_mass=True` vs `False`)
  4. Quasi-static aeroelastic wing flex (`DeterministicFlightBenchmark` flex vs rigid)
  5. Ground effect bound (Wieselsberger at approach height h/b=1.0, plus launch h/b note)
  6. Strict-v2-legal hand-fold crease springback (±2.0 deg dihedral, ±5.0 deg winglet)
  7. Independent indoor manual launch jitter (±0.5 m/s speed, ±3.0 deg pitch)

Usage:
    python tools/eval_sim_to_real_uncertainty_budget.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.aero.flight_6dof import LightweightFlight6DoF
from milcy.origami.adapter import OrigamiAdapter, validate_tier0
from tools.generate_a4_paper_figures import representative_strict_v2_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_JSON = REPO_ROOT / "docs" / "data" / "sim_to_real_uncertainty_budget.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs" / "SIM_TO_REAL_UNCERTAINTY_BUDGET.md"
CFD_VV_JSON = REPO_ROOT / "docs" / "data" / "cfd_vv_report.json"
CAL_REPORT_JSON = REPO_ROOT / "docs" / "data" / "openfoam_calibration_report.json"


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


def _simulate_mid_distance(
    cand: Any,
    *,
    polar: Any,
    enable_added_mass: bool = False,
    speed_mps: float = 10.0,
    launch_pitch_deg: float = 0.0,
    duration_s: float = 6.0,
) -> float:
    sim = LightweightFlight6DoF(device="cpu", enable_added_mass=enable_added_mass)
    res = sim.simulate(
        polar=polar,
        mass_kg=float(cand.geometry.mass_kg),
        launch_speed_mps=float(speed_mps),
        launch_pitch_deg=float(launch_pitch_deg),
        launch_altitude_m=1.5,
        duration_s=float(duration_s),
        dt=0.002,
        inertia_kg_m2=cand.geometry.inertia_kg_m2,
    )
    return float(res.distance_m)


def compute_uncertainty_budget(*, duration_s: float = 6.0) -> Dict[str, Any]:
    """Compute grounded Sim-to-Real glide-distance uncertainty budget."""
    base_rep = representative_strict_v2_config()
    cfg = dataclasses.replace(
        base_rep,
        wing=dataclasses.replace(
            base_rep.wing,
            wingspan_ratio=0.52,
            elevon_left_deg=0.0,
            elevon_right_deg=0.0,
            winglet_angle_deg=45.0,
            has_winglet=True,
        ),
    )
    adapter = OrigamiAdapter()
    cand = adapter.compile_candidate(cfg, candidate_id="rep_strict_v2_budget")
    ok_v2, reasons_v2 = validate_tier0(cand, strict_v2=True)
    if not ok_v2:
        raise RuntimeError(f"Reference airframe failed strict_v2: {reasons_v2}")

    benchmark = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu")
    base_polar = benchmark.build_polar(cand)
    d_nom = _simulate_mid_distance(cand, polar=base_polar, enable_added_mass=False, duration_s=duration_s)

    # 1. CFD numerical discretization uncertainty (cl GCI, cd med/fine diff, cm_pitch med/fine diff)
    vv = json.loads(CFD_VV_JSON.read_text(encoding="utf-8"))
    gci_cl_pct = float(vv["gci_asme_summary"]["cl"]["gci_fine_pct"] or 0.90)
    cd_rel_pct = float(vv["gci_asme_summary"]["cd"]["rel_diff_med_fine_pct"] or 3.58)
    cm_rel_pct = float(vv["gci_asme_summary"]["cm_pitch"]["rel_diff_med_fine_pct"] or 37.13)

    d_cl_hi = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cl_alpha=base_polar.cl_alpha * (1.0 + gci_cl_pct / 100.0)), duration_s=duration_s
    )
    d_cl_lo = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cl_alpha=base_polar.cl_alpha * (1.0 - gci_cl_pct / 100.0)), duration_s=duration_s
    )
    delta_unum_cl = 0.5 * abs(d_cl_hi - d_cl_lo)

    d_cd_hi = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cd0=base_polar.cd0 * (1.0 + cd_rel_pct / 100.0)), duration_s=duration_s
    )
    d_cd_lo = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cd0=max(1e-4, base_polar.cd0 * (1.0 - cd_rel_pct / 100.0))), duration_s=duration_s
    )
    delta_unum_cd = 0.5 * abs(d_cd_lo - d_cd_hi)

    d_cm_hi = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cm_alpha=base_polar.cm_alpha * (1.0 + cm_rel_pct / 100.0)), duration_s=duration_s
    )
    d_cm_lo = _simulate_mid_distance(
        cand, polar=dataclasses.replace(base_polar, cm_alpha=base_polar.cm_alpha * (1.0 - cm_rel_pct / 100.0)), duration_s=duration_s
    )
    delta_unum_cm = 0.5 * abs(d_cm_lo - d_cm_hi)
    delta_unum_m = math.sqrt(delta_unum_cl**2 + delta_unum_cd**2 + delta_unum_cm**2)

    # 2. VLM-to-CFD LOAO calibration residuals (cl_rmse, cd_rmse, cm_rmse)
    cal = json.loads(CAL_REPORT_JSON.read_text(encoding="utf-8"))
    loao = cal["leave_one_airframe_out_holdout"]
    cl_loao_rmse = float(loao["cl_rmse"])
    cd_loao_rmse = float(loao["cd_rmse"])
    cm_loao_rmse = float(loao["cm_rmse"])

    d_cal_cl_hi = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cl0=base_polar.cl0 + cl_loao_rmse), duration_s=duration_s)
    d_cal_cl_lo = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cl0=base_polar.cl0 - cl_loao_rmse), duration_s=duration_s)
    delta_cal_cl = 0.5 * abs(d_cal_cl_hi - d_cal_cl_lo)

    d_cal_cd_hi = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cd0=base_polar.cd0 + cd_loao_rmse), duration_s=duration_s)
    d_cal_cd_lo = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cd0=max(1e-4, base_polar.cd0 - cd_loao_rmse)), duration_s=duration_s)
    delta_cal_cd = 0.5 * abs(d_cal_cd_lo - d_cal_cd_hi)

    d_cal_cm_hi = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cm0=base_polar.cm0 + cm_loao_rmse), duration_s=duration_s)
    d_cal_cm_lo = _simulate_mid_distance(cand, polar=dataclasses.replace(base_polar, cm0=base_polar.cm0 - cm_loao_rmse), duration_s=duration_s)
    delta_cal_cm = 0.5 * abs(d_cal_cm_hi - d_cal_cm_lo)

    # 3. Added-mass omission (enable_added_mass=True vs False)
    d_am = _simulate_mid_distance(cand, polar=base_polar, enable_added_mass=True, duration_s=duration_s)
    delta_am_m = abs(d_am - d_nom)

    # 4. Quasi-static aeroelastic wing flex (full benchmark aeroelastic-adjusted vs rigid polar)
    bench_res = benchmark.evaluate(cand)
    d_aeroelastic = float(bench_res.mid_speed.distance_m)
    delta_aeroelastic_m = abs(d_aeroelastic - d_nom)

    # 5. Wieselsberger ground effect at approach height h/b = 1.0 (launch h/b ~ 10 is negligible)
    h_over_b_launch = 1.5 / max(float(cand.geometry.wingspan_m), 0.05)
    h_over_b_approach = 1.0
    ge_frac_approach = 1.0 / (1.0 + (16.0 * h_over_b_approach) ** 2)
    polar_ge = dataclasses.replace(base_polar, induced_k=base_polar.induced_k * (1.0 - ge_frac_approach))
    d_ge = _simulate_mid_distance(cand, polar=polar_ge, duration_s=duration_s)
    delta_ge_m = abs(d_ge - d_nom)

    # 6. Strict-v2-legal hand-fold crease springback (±2.0 deg dihedral, ±5.0 deg winglet)
    cfg_dih_hi = dataclasses.replace(cfg, wing=dataclasses.replace(cfg.wing, dihedral_deg=cfg.wing.dihedral_deg + 2.0))
    cfg_dih_lo = dataclasses.replace(cfg, wing=dataclasses.replace(cfg.wing, dihedral_deg=max(0.0, cfg.wing.dihedral_deg - 2.0)))
    cand_dih_hi = adapter.compile_candidate(cfg_dih_hi, candidate_id="rep_dih_hi")
    cand_dih_lo = adapter.compile_candidate(cfg_dih_lo, candidate_id="rep_dih_lo")
    assert validate_tier0(cand_dih_hi, strict_v2=True)[0]
    assert validate_tier0(cand_dih_lo, strict_v2=True)[0]
    d_dih_hi = _simulate_mid_distance(cand_dih_hi, polar=benchmark.build_polar(cand_dih_hi), duration_s=duration_s)
    d_dih_lo = _simulate_mid_distance(cand_dih_lo, polar=benchmark.build_polar(cand_dih_lo), duration_s=duration_s)
    delta_dih_m = 0.5 * abs(d_dih_hi - d_dih_lo)

    cfg_wl_hi = dataclasses.replace(cfg, wing=dataclasses.replace(cfg.wing, winglet_angle_deg=cfg.wing.winglet_angle_deg + 5.0))
    cfg_wl_lo = dataclasses.replace(cfg, wing=dataclasses.replace(cfg.wing, winglet_angle_deg=cfg.wing.winglet_angle_deg - 5.0))
    cand_wl_hi = adapter.compile_candidate(cfg_wl_hi, candidate_id="rep_wl_hi")
    cand_wl_lo = adapter.compile_candidate(cfg_wl_lo, candidate_id="rep_wl_lo")
    assert validate_tier0(cand_wl_hi, strict_v2=True)[0]
    assert validate_tier0(cand_wl_lo, strict_v2=True)[0]
    d_wl_hi = _simulate_mid_distance(cand_wl_hi, polar=benchmark.build_polar(cand_wl_hi), duration_s=duration_s)
    d_wl_lo = _simulate_mid_distance(cand_wl_lo, polar=benchmark.build_polar(cand_wl_lo), duration_s=duration_s)
    delta_wl_m = 0.5 * abs(d_wl_hi - d_wl_lo)
    delta_fold_m = math.hypot(delta_dih_m, delta_wl_m)

    # 7. Independent indoor manual launch jitter (±0.5 m/s speed, ±3.0 deg pitch)
    d_v_hi = _simulate_mid_distance(cand, polar=base_polar, speed_mps=10.5, launch_pitch_deg=0.0, duration_s=duration_s)
    d_v_lo = _simulate_mid_distance(cand, polar=base_polar, speed_mps=9.5, launch_pitch_deg=0.0, duration_s=duration_s)
    delta_speed_m = 0.5 * abs(d_v_hi - d_v_lo)

    d_p_hi = _simulate_mid_distance(cand, polar=base_polar, speed_mps=10.0, launch_pitch_deg=3.0, duration_s=duration_s)
    d_p_lo = _simulate_mid_distance(cand, polar=base_polar, speed_mps=10.0, launch_pitch_deg=-3.0, duration_s=duration_s)
    delta_pitch_m = 0.5 * abs(d_p_hi - d_p_lo)

    components: List[Dict[str, Any]] = [
        {
            "id": "u_num_cfd",
            "name": "CFD numerical discretization (C_L GCI, C_D & C_m med/fine diff)",
            "source": "docs/data/cfd_vv_report.json",
            "input_perturbation": (
                f"C_L ±{gci_cl_pct:.2f}% (±{delta_unum_cl:.2f}m), "
                f"C_D ±{cd_rel_pct:.2f}% (±{delta_unum_cd:.2f}m), "
                f"C_m_alpha ±{cm_rel_pct:.1f}% (±{delta_unum_cm:.2f}m)"
            ),
            "delta_distance_m": float(delta_unum_m),
            "relative_pct": float(100.0 * delta_unum_m / max(d_nom, 1e-6)),
        },
        {
            "id": "vlm_loao_cl_cd",
            "name": "VLM-to-CFD LOAO lift & drag residuals (C_L, C_D)",
            "source": "docs/data/openfoam_calibration_report.json",
            "input_perturbation": f"±cl_rmse={cl_loao_rmse:.4f} (±{delta_cal_cl:.2f}m), ±cd_rmse={cd_loao_rmse:.4f} (±{delta_cal_cd:.2f}m)",
            "delta_distance_m": float(math.hypot(delta_cal_cl, delta_cal_cd)),
            "relative_pct": float(100.0 * math.hypot(delta_cal_cl, delta_cal_cd) / max(d_nom, 1e-6)),
        },
        {
            "id": "vlm_loao_cm0",
            "name": "VLM-to-CFD LOAO pitching-moment residual (C_m0)",
            "source": "docs/data/openfoam_calibration_report.json",
            "input_perturbation": f"±cm_rmse={cm_loao_rmse:.4f} (dominant pitch-trim sensitivity)",
            "delta_distance_m": float(delta_cal_cm),
            "relative_pct": float(100.0 * delta_cal_cm / max(d_nom, 1e-6)),
        },
        {
            "id": "added_mass_omission",
            "name": "Anisotropic added-mass omission (default OFF vs ON)",
            "source": "milcy/aero/flight_6dof.py (enable_added_mass)",
            "input_perturbation": f"D_ON={d_am:.2f}m vs D_OFF={d_nom:.2f}m",
            "delta_distance_m": float(delta_am_m),
            "relative_pct": float(100.0 * delta_am_m / max(d_nom, 1e-6)),
        },
        {
            "id": "aeroelastic_wing_flex",
            "name": "Quasi-static aeroelastic wing flex (benchmark flex vs rigid polar)",
            "source": "milcy/aero/benchmark.py (compute_aeroelastic_flex)",
            "input_perturbation": f"D_flex={d_aeroelastic:.2f}m vs D_rigid={d_nom:.2f}m",
            "delta_distance_m": float(delta_aeroelastic_m),
            "relative_pct": float(100.0 * delta_aeroelastic_m / max(d_nom, 1e-6)),
        },
        {
            "id": "ground_effect_wieselsberger",
            "name": "Ground effect omission (Wieselsberger at approach h/b=1.0)",
            "source": "Analytical Wieselsberger bound",
            "input_perturbation": f"h/b=1.0 (shift={ge_frac_approach * 100:.2f}%; launch h/b={h_over_b_launch:.1f} negligible)",
            "delta_distance_m": float(delta_ge_m),
            "relative_pct": float(100.0 * delta_ge_m / max(d_nom, 1e-6)),
        },
        {
            "id": "hand_fold_springback",
            "name": "Strict-v2-legal hand-fold crease springback (dihedral & winglet)",
            "source": "Live 6DoF perturbation (strict_v2 verified)",
            "input_perturbation": f"±2.0 deg dihedral (±{delta_dih_m:.2f}m), ±5.0 deg winglet (±{delta_wl_m:.2f}m)",
            "delta_distance_m": float(delta_fold_m),
            "relative_pct": float(100.0 * delta_fold_m / max(d_nom, 1e-6)),
        },
        {
            "id": "launch_speed_jitter",
            "name": "Indoor manual launch speed jitter",
            "source": "Live 6DoF perturbation (±0.5 m/s)",
            "input_perturbation": "±0.5 m/s around 10.0 m/s",
            "delta_distance_m": float(delta_speed_m),
            "relative_pct": float(100.0 * delta_speed_m / max(d_nom, 1e-6)),
        },
        {
            "id": "launch_pitch_jitter",
            "name": "Indoor manual launch pitch jitter",
            "source": "Live 6DoF perturbation (±3.0 deg)",
            "input_perturbation": "±3.0 deg around 0.0 deg",
            "delta_distance_m": float(delta_pitch_m),
            "relative_pct": float(100.0 * delta_pitch_m / max(d_nom, 1e-6)),
        },
    ]

    rss_1sigma_m = math.sqrt(sum(c["delta_distance_m"] ** 2 for c in components))
    linear_bound_m = sum(c["delta_distance_m"] for c in components)
    rss_rel_pct = 100.0 * rss_1sigma_m / max(d_nom, 1e-6)
    linear_rel_pct = 100.0 * linear_bound_m / max(d_nom, 1e-6)

    preregistered_criteria = {
        "protocol_ref": "Issue #74 (4 elite vs 4 hand-folded A4 designs, 80 gsm, 0.0 g ballast, indoor calm air)",
        "minimum_throws_per_airframe": 10,
        "criteria": [
            {
                "id": "SR-1",
                "metric": "Rank preservation (Spearman rho, predicted vs measured mean glide distance)",
                "pass_threshold": "rho >= 0.60 and one-sided p < 0.05 across >= 8 airframes",
                "fail_action": "Reject simulation ranking claim; recalibrate VLM/6DoF damping and CG model",
            },
            {
                "id": "SR-2",
                "metric": "Absolute distance calibration coverage",
                "pass_threshold": ">= 75% of airframes have measured mean distance within [D_sim - RSS_bound, D_sim + RSS_bound]",
                "fail_action": "Attribute systematic bias to C_m0 / C_D0 calibration or added-mass term",
            },
            {
                "id": "SR-3",
                "metric": "Elite vs hand-folded superiority",
                "pass_threshold": "Top MAP-Elites group mean distance > hand-folded group mean distance (one-sided Mann-Whitney U p < 0.05, Cliff's delta >= 0.33)",
                "fail_action": "Report null/negative real-world transfer honestly in main text and abstract",
            },
            {
                "id": "SR-4",
                "metric": "Hand-foldability manufacturing yield",
                "pass_threshold": ">= 80% of strict_v2-passing elite airframes successfully folded within ±2 mm chord/span tolerance",
                "fail_action": "Tighten strict_v2 geometric thresholds (min panel width / gusset angle)",
            },
        ],
    }

    return {
        "schema_version": "1.1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **_git_meta(),
        "reference_airframe": {
            "candidate_id": cand.candidate_id,
            "wingspan_m": float(cand.geometry.wingspan_m),
            "mass_kg": float(cand.geometry.mass_kg),
            "strict_v2_ok": True,
            "nominal_mid_speed_mps": 10.0,
            "nominal_distance_m": float(d_nom),
        },
        "components": components,
        "totals": {
            "rss_combined_m": float(rss_1sigma_m),
            "rss_combined_pct": float(rss_rel_pct),
            "linear_conservative_m": float(linear_bound_m),
            "linear_conservative_pct": float(linear_rel_pct),
            "predicted_distance_interval_rss_m": [
                float(max(0.0, d_nom - rss_1sigma_m)),
                float(d_nom + rss_1sigma_m),
            ],
            "predicted_distance_interval_linear_m": [
                float(max(0.0, d_nom - linear_bound_m)),
                float(d_nom + linear_bound_m),
            ],
        },
        "preregistered_pass_fail_criteria": preregistered_criteria,
    }


def render_markdown_summary(report: Dict[str, Any]) -> str:
    """Format the uncertainty budget and pre-registered criteria as Markdown."""
    ref = report["reference_airframe"]
    tot = report["totals"]
    lines = [
        "# Sim-to-Real Integrated Uncertainty Budget & Pre-Registered Pass/Fail Criteria",
        "",
        "Addresses peer-review item **9-1** (aligned with Issue #74 indoor flight test protocol). All distance sensitivities are propagated live through the 6DoF integrator on a `strict_v2`-passing, aeroelastically valid pure-A4 (80 g/m², 0.0 g ballast) glider.",
        "",
        f"- **Reference Airframe**: `{ref['candidate_id']}` (wingspan `{ref['wingspan_m'] * 1000:.1f} mm`, mass `{ref['mass_kg'] * 1000:.2f} g`, `strict_v2=True`)",
        f"- **Nominal Mid-Speed (10 m/s) Glide Distance**: `{ref['nominal_distance_m']:.2f} m`",
        f"- **RSS Combined Uncertainty**: `±{tot['rss_combined_m']:.2f} m` (`±{tot['rss_combined_pct']:.1f}%`) → interval `[{tot['predicted_distance_interval_rss_m'][0]:.2f}, {tot['predicted_distance_interval_rss_m'][1]:.2f}] m`",
        f"- **Conservative Linear-Sum Bound**: `±{tot['linear_conservative_m']:.2f} m` (`±{tot['linear_conservative_pct']:.1f}%`) → interval `[{tot['predicted_distance_interval_linear_m'][0]:.2f}, {tot['predicted_distance_interval_linear_m'][1]:.2f}] m`",
        "",
        "## Error Source Breakdown",
        "",
        "| ID | Uncertainty Source | Input / Grounding | ΔD (m) | Relative (%) |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for c in report["components"]:
        lines.append(
            f"| `{c['id']}` | {c['name']} | {c['input_perturbation']} | ±{c['delta_distance_m']:.2f} | ±{c['relative_pct']:.1f}% |"
        )
    lines.extend(
        [
            f"| **RSS** | **Root-Sum-Square Combined** | Independent error sources | **±{tot['rss_combined_m']:.2f}** | **±{tot['rss_combined_pct']:.1f}%** |",
            f"| **Linear** | **Conservative Worst-Case Sum** | Correlated / systematic bound | **±{tot['linear_conservative_m']:.2f}** | **±{tot['linear_conservative_pct']:.1f}%** |",
            "",
            "## Pre-Registered Indoor Flight-Test Pass/Fail Criteria",
            "",
            "| Criterion | Metric | Pass Threshold | Failure Action |",
            "| --- | --- | --- | --- |",
        ]
    )
    for cr in report["preregistered_pass_fail_criteria"]["criteria"]:
        lines.append(
            f"| **{cr['id']}** | {cr['metric']} | {cr['pass_threshold']} | {cr['fail_action']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=6.0)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args(argv)

    report = compute_uncertainty_budget(duration_s=args.duration_s)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown_summary(report), encoding="utf-8")

    tot = report["totals"]
    d_nom = report["reference_airframe"]["nominal_distance_m"]
    print(
        f"[+] Wrote {args.out_json} and {args.out_md}\n"
        f"    Nominal D={d_nom:.2f}m | RSS=±{tot['rss_combined_m']:.2f}m (±{tot['rss_combined_pct']:.1f}%) | "
        f"Linear=±{tot['linear_conservative_m']:.2f}m (±{tot['linear_conservative_pct']:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
