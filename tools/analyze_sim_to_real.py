#!/usr/bin/env python3
"""A4 physical Sim-to-Real flight test template generator and statistical analyzer (ISS-511).

Subcommands:
  1. init-template : Compute current HEAD DeterministicFlightBenchmark + Stage-4 predictions
                     for the 3 hand-designed reference baselines (plus optional elite JSON)
                     and write a ready-to-fill CSV trial recording template.
  2. analyze       : Parse recorded physical flight trials CSV and emit publication-ready
                     JSON + Markdown Sim-to-Real agreement reports (per-design mean/std/median/IQR,
                     Spearman rho with p-value & deterministic bootstrap 95% CI, Kendall tau-b,
                     Bland-Altman bias ± 1.96 SD, MAE / RMSE / MAPE, and provenance).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, mannwhitneyu, spearmanr

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from milcy.aero.benchmark import DeterministicFlightBenchmark
from milcy.eval.robustness import RobustnessEvaluator
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter
from tools.run_paper_benchmarks import reference_hand_designs

CSV_FIELDNAMES = (
    "design_id",
    "trial_idx",
    "launch_speed_class",
    "sim_distance_m",
    "sim_dist_6ms_m",
    "sim_dist_10ms_m",
    "sim_composite_score",
    "sim_stage4_robustness",
    "measured_distance_m",
    "flight_time_s",
    "lateral_deviation_m",
    "paper_gsm",
    "launch_height_m",
    "crash_or_roll_divergence",
    "notes",
)


def _build_provenance(command: Optional[str] = None) -> Dict[str, str]:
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


def _config_from_dict(raw: Dict[str, Any]) -> ParametricOrigamiConfig:
    return ParametricOrigamiConfig.from_dict(raw)


_G_MPS2 = 9.80665
_SPEED_CLASS_MPS = {"low_6ms": 6.0, "mid_10ms": 10.0}


def _speed_mps_for_class(speed_class: str) -> Optional[float]:
    if speed_class in _SPEED_CLASS_MPS:
        return _SPEED_CLASS_MPS[speed_class]
    m = re.search(r"(\d+(?:\.\d+)?)ms", speed_class.lower())
    return float(m.group(1)) if m else None


def _specific_energy_height_m(launch_height_m: float, speed_class: str) -> float:
    h0 = max(float(launch_height_m), 1.0e-3)
    v0 = _speed_mps_for_class(speed_class)
    if v0 is None:
        return h0
    return h0 + (v0 * v0) / (2.0 * _G_MPS2)


def _load_additional_elites(path: Path) -> Dict[str, ParametricOrigamiConfig]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, ParametricOrigamiConfig] = {}
    if isinstance(data, dict):
        for name, cfg_raw in data.items():
            if isinstance(cfg_raw, dict):
                cfg_dict = cfg_raw["config"] if "config" in cfg_raw and isinstance(cfg_raw["config"], dict) else cfg_raw
                out[str(name)] = _config_from_dict(cfg_dict)
    elif isinstance(data, list):
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            name = str(item.get("design_id") or item.get("candidate_id") or f"elite_{idx + 1}")
            cfg_dict = item["config"] if "config" in item and isinstance(item["config"], dict) else item
            out[name] = _config_from_dict(cfg_dict)
    return out


def init_template(
    output_csv: Path,
    *,
    trials_per_design: int = 10,
    elites_json: Optional[Path] = None,
    speed_class: str = "low_6ms",
    duration_s: float = 6.0,
    include_stage4: bool = True,
) -> Dict[str, Any]:
    """Generate a CSV recording template pre-populated with HEAD simulation predictions."""
    if trials_per_design < 1:
        raise ValueError(f"trials_per_design must be >= 1, got {trials_per_design}")
    if speed_class not in ("low_6ms", "mid_10ms", "both"):
        raise ValueError(f"Unsupported speed_class '{speed_class}'. Use 'low_6ms', 'mid_10ms', or 'both'.")

    designs: Dict[str, ParametricOrigamiConfig] = reference_hand_designs()
    if elites_json is not None:
        designs.update(_load_additional_elites(elites_json))

    bench = DeterministicFlightBenchmark(duration_s=duration_s, dt=0.002, device="cpu", perturbation_weight=0.25)
    rob_eval = RobustnessEvaluator(benchmark=bench, duration_s=duration_s, dt=0.002, device="cpu")
    adapter = OrigamiAdapter()

    speed_classes = ("low_6ms", "mid_10ms") if speed_class == "both" else (speed_class,)
    rows: List[Dict[str, Any]] = []
    design_preds: Dict[str, Dict[str, float]] = {}

    for design_id, cfg in designs.items():
        cand = adapter.compile_candidate(cfg, candidate_id=design_id)
        res = bench.evaluate_candidate(cand)
        dist_6 = float(res.low_speed.distance_m)
        dist_10 = float(res.mid_speed.distance_m)
        comp = float(res.composite_score) if res.valid else 0.0
        s4 = float(rob_eval.evaluate(cand, seed=42).overall_robustness_score) if (include_stage4 and res.valid) else 0.0
        design_preds[design_id] = {
            "sim_dist_6ms_m": dist_6,
            "sim_dist_10ms_m": dist_10,
            "sim_composite_score": comp,
            "sim_stage4_robustness": s4,
            "paper_gsm": float(cfg.paper_gsm),
        }
        for sc in speed_classes:
            sim_dist = dist_6 if sc == "low_6ms" else dist_10
            for trial_idx in range(1, trials_per_design + 1):
                rows.append(
                    {
                        "design_id": design_id,
                        "trial_idx": trial_idx,
                        "launch_speed_class": sc,
                        "sim_distance_m": f"{sim_dist:.4f}",
                        "sim_dist_6ms_m": f"{dist_6:.4f}",
                        "sim_dist_10ms_m": f"{dist_10:.4f}",
                        "sim_composite_score": f"{comp:.4f}",
                        "sim_stage4_robustness": f"{s4:.4f}",
                        "measured_distance_m": "",
                        "flight_time_s": "",
                        "lateral_deviation_m": "",
                        "paper_gsm": f"{float(cfg.paper_gsm):.1f}",
                        "launch_height_m": "1.50",
                        "crash_or_roll_divergence": "",
                        "notes": "",
                    }
                )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output_csv": str(output_csv),
        "design_count": len(designs),
        "row_count": len(rows),
        "designs": design_preds,
    }


def _summarize_1d(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "iqr": 0.0, "q25": 0.0, "cvar20": 0.0}
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    sorted_arr = np.sort(arr)
    k_tail = max(1, int(math.ceil(0.20 * sorted_arr.size)))
    cvar20 = float(np.mean(sorted_arr[:k_tail]))
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "cvar20": cvar20,
    }


def _bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, int]:
    """Deterministic percentile 95% CI for Spearman rho via paired resampling."""
    n = int(x.size)
    if n < 2:
        return 0.0, 0.0, 0
    rng = np.random.default_rng(int(seed))
    samples: List[float] = []
    for _ in range(max(1, int(n_bootstrap))):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.all(xb == xb[0]) or np.all(yb == yb[0]):
            continue
        r = float(spearmanr(xb, yb).statistic)
        if math.isfinite(r):
            samples.append(r)
    if not samples:
        base_r = float(spearmanr(x, y).statistic)
        base_r = base_r if math.isfinite(base_r) else 0.0
        return base_r, base_r, 0
    lo, hi = np.percentile(np.asarray(samples, dtype=float), [2.5, 97.5])
    return float(lo), float(hi), len(samples)


def _bland_altman(sim_vals: np.ndarray, meas_vals: np.ndarray) -> Dict[str, float]:
    """Compute Bland-Altman systematic bias (measured - sim) and 95% limits of agreement."""
    diffs = meas_vals - sim_vals
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
    return {
        "mean_diff_m": mean_diff,
        "std_diff_m": std_diff,
        "loa_low_m": mean_diff - 1.96 * std_diff,
        "loa_high_m": mean_diff + 1.96 * std_diff,
    }


def _error_metrics(sim_vals: np.ndarray, meas_vals: np.ndarray) -> Dict[str, float]:
    errs = meas_vals - sim_vals
    mae = float(np.mean(np.abs(errs)))
    rmse = float(np.sqrt(np.mean(errs * errs)))
    pos_mask = np.abs(meas_vals) > 1.0e-6
    if np.any(pos_mask):
        mape_pct = float(np.mean(np.abs(errs[pos_mask]) / np.abs(meas_vals[pos_mask])) * 100.0)
    else:
        mape_pct = 0.0
    smape_denom = np.maximum(np.abs(meas_vals) + np.abs(sim_vals), 1.0e-9)
    smape_pct = float(np.mean(2.0 * np.abs(errs) / smape_denom) * 100.0)
    return {
        "mae_m": mae,
        "rmse_m": rmse,
        "mape_pct": mape_pct,
        "mape_valid_count": int(np.sum(pos_mask)),
        "smape_pct": smape_pct,
    }


def _parse_flag(raw: str) -> Optional[bool]:
    tok = raw.strip().lower()
    if not tok:
        return None
    if tok in ("1", "true", "yes", "y", "crash", "roll"):
        return True
    if tok in ("0", "false", "no", "n", "ok", "none"):
        return False
    return None


def _summarize_stratum(
    by_group: Dict[str, List[Dict[str, Any]]],
    *,
    bootstrap: int,
    seed: int,
    pooled_speed_confounded: bool = False,
) -> Dict[str, Any]:
    """Compute per-group stats, §4 glide/crash/composite/Mann-Whitney metrics, and agreement."""
    per_group: Dict[str, Dict[str, Any]] = {}
    sim_means: List[float] = []
    meas_means: List[float] = []
    meas_medians: List[float] = []
    comp_scores: List[float] = []
    comp_medians: List[float] = []
    all_trial_sim: List[float] = []
    all_trial_meas: List[float] = []
    sim_energy_grs: List[float] = []
    meas_energy_gr_means: List[float] = []
    meas_energy_gr_medians: List[float] = []
    elite_trials: List[float] = []
    ref_trials: List[float] = []
    elite_design_medians: List[float] = []
    ref_design_medians: List[float] = []

    for gkey in sorted(by_group.keys()):
        recs = by_group[gkey]
        s_arr = [float(r["sim_distance_m"]) for r in recs]
        m_arr = [float(r["measured_distance_m"]) for r in recs]
        h_arr = [max(float(r.get("launch_height_m", 1.5)), 1.0e-3) for r in recs]
        gr_arr = [m / h for m, h in zip(m_arr, h_arr)]
        m_stats = _summarize_1d(m_arr)
        gr_stats = _summarize_1d(gr_arr)
        s_mean = float(np.mean(s_arr))
        did = str(recs[0]["design_id"])
        sc = str(recs[0]["launch_speed_class"])
        he_arr = [_specific_energy_height_m(h, sc) for h in h_arr]
        sim_egr = float(np.mean([s / he for s, he in zip(s_arr, he_arr)]))
        meas_egr_stats = _summarize_1d([m / he for m, he in zip(m_arr, he_arr)])
        entry: Dict[str, Any] = {
            "design_id": did,
            "launch_speed_class": sc,
            "n_trials": len(recs),
            "sim_distance_m": s_mean,
            "measured_mean_m": m_stats["mean"],
            "measured_std_m": m_stats["std"],
            "measured_median_m": m_stats["median"],
            "measured_iqr_m": m_stats["iqr"],
            "measured_q25_m": m_stats["q25"],
            "measured_cvar20_m": m_stats["cvar20"],
            "bias_m": m_stats["mean"] - s_mean,
            "effective_glide_ratio_mean": gr_stats["mean"],
            "effective_glide_ratio_median": gr_stats["median"],
            "sim_energy_glide_ratio": sim_egr,
            "measured_energy_glide_ratio_mean": meas_egr_stats["mean"],
            "measured_energy_glide_ratio_median": meas_egr_stats["median"],
        }
        crash_flags = [bool(r["crash_or_roll_divergence"]) for r in recs if r.get("crash_or_roll_divergence") is not None]
        if crash_flags:
            c_cnt = sum(1 for f in crash_flags if f)
            entry["crash_or_roll_divergence_count"] = c_cnt
            entry["crash_or_roll_divergence_rate"] = float(c_cnt) / float(len(crash_flags))
        comp_vals = [float(r["sim_composite_score"]) for r in recs if r.get("sim_composite_score") is not None]
        if comp_vals:
            c_mean = float(np.mean(comp_vals))
            entry["sim_composite_score"] = c_mean
            comp_scores.append(c_mean)
            comp_medians.append(m_stats["median"])
        ft_vals = [float(r["flight_time_s"]) for r in recs if "flight_time_s" in r]
        if ft_vals:
            entry["flight_time_mean_s"] = float(np.mean(ft_vals))
        lat_vals = [float(r["lateral_deviation_m"]) for r in recs if "lateral_deviation_m" in r]
        if lat_vals:
            entry["lateral_deviation_mean_m"] = float(np.mean(lat_vals))

        per_group[gkey] = entry
        sim_means.append(s_mean)
        meas_means.append(m_stats["mean"])
        meas_medians.append(m_stats["median"])
        all_trial_sim.extend(s_arr)
        all_trial_meas.extend(m_arr)
        sim_energy_grs.append(sim_egr)
        meas_energy_gr_means.append(meas_egr_stats["mean"])
        meas_energy_gr_medians.append(meas_egr_stats["median"])
        if did.startswith("ref_"):
            ref_trials.extend(m_arr)
            ref_design_medians.append(m_stats["median"])
        else:
            elite_trials.extend(m_arr)
            elite_design_medians.append(m_stats["median"])

    sim_vec = np.asarray(sim_means, dtype=float)
    meas_mean_vec = np.asarray(meas_means, dtype=float)
    meas_med_vec = np.asarray(meas_medians, dtype=float)
    trial_sim_vec = np.asarray(all_trial_sim, dtype=float)
    trial_meas_vec = np.asarray(all_trial_meas, dtype=float)

    sp_res = spearmanr(sim_vec, meas_mean_vec)
    sp_rho = float(sp_res.statistic) if math.isfinite(float(sp_res.statistic)) else 0.0
    sp_p = float(sp_res.pvalue) if math.isfinite(float(sp_res.pvalue)) else 1.0
    ci_lo, ci_hi, valid_boot = _bootstrap_spearman_ci(sim_vec, meas_mean_vec, n_bootstrap=bootstrap, seed=seed)

    sp_med_res = spearmanr(sim_vec, meas_med_vec)
    sp_med_rho = float(sp_med_res.statistic) if math.isfinite(float(sp_med_res.statistic)) else 0.0

    kt_res = kendalltau(sim_vec, meas_mean_vec, variant="b")
    kt_tau = float(kt_res.statistic) if math.isfinite(float(kt_res.statistic)) else 0.0
    kt_p = float(kt_res.pvalue) if math.isfinite(float(kt_res.pvalue)) else 1.0

    comp_corr: Optional[Dict[str, float]] = None
    if len(comp_scores) >= 2:
        c_vec = np.asarray(comp_scores, dtype=float)
        cm_vec = np.asarray(comp_medians, dtype=float)
        if not (np.all(c_vec == c_vec[0]) or np.all(cm_vec == cm_vec[0])):
            cs_res = spearmanr(c_vec, cm_vec)
            comp_corr = {
                "rho": float(cs_res.statistic) if math.isfinite(float(cs_res.statistic)) else 0.0,
                "p_value": float(cs_res.pvalue) if math.isfinite(float(cs_res.pvalue)) else 1.0,
            }


    elite_vs_ref: Optional[Dict[str, Any]] = None
    if len(elite_trials) >= 2 and len(ref_trials) >= 2:
        mw_u, mw_p = mannwhitneyu(elite_trials, ref_trials, alternative="two-sided")
        elite_vs_ref = {
            "unit": "trial_pooled_legacy",
            "pseudoreplication_warning": True,
            "u_statistic": float(mw_u),
            "p_value": float(mw_p),
            "elite_n": float(len(elite_trials)),
            "reference_n": float(len(ref_trials)),
            "elite_median_m": float(np.median(elite_trials)),
            "reference_median_m": float(np.median(ref_trials)),
            "unit_of_analysis": "trial_pooled_legacy",
        }

    elite_vs_ref_design: Optional[Dict[str, Any]] = None
    if (not pooled_speed_confounded) and len(elite_design_medians) >= 2 and len(ref_design_medians) >= 2:
        n_e = len(elite_design_medians)
        n_r = len(ref_design_medians)
        dmw_u, dmw_p = mannwhitneyu(elite_design_medians, ref_design_medians, alternative="two-sided")
        cliffs_d = float((2.0 * float(dmw_u)) / float(n_e * n_r) - 1.0)
        min_p = min(1.0, float(2.0 / math.comb(n_e + n_r, n_e)))
        elite_vs_ref_design = {
            "unit": "design",
            "u_statistic": float(dmw_u),
            "p_value": float(dmw_p),
            "cliffs_delta": cliffs_d,
            "elite_design_n": n_e,
            "reference_design_n": n_r,
            "elite_median_m": float(np.median(elite_design_medians)),
            "reference_median_m": float(np.median(ref_design_medians)),
            "elite_design_median_m": float(np.median(elite_design_medians)),
            "reference_design_median_m": float(np.median(ref_design_medians)),
            "min_achievable_p_value": min_p,
            "min_achievable_two_sided_p": min_p,
            "underpowered_alpha_0_05": bool(min_p >= 0.05),
            "underpowered_for_alpha_0_05": bool(min_p >= 0.05),
            "unit_of_analysis": "design_median",
        }
    if elite_vs_ref is not None:
        elite_vs_ref["design_level"] = elite_vs_ref_design

    sim_egr_vec = np.asarray(sim_energy_grs, dtype=float)
    meas_egr_vec = np.asarray(meas_energy_gr_means, dtype=float)
    meas_egr_med_vec = np.asarray(meas_energy_gr_medians, dtype=float)
    egr_sp_res = spearmanr(sim_egr_vec, meas_egr_vec)
    egr_sp_rho = float(egr_sp_res.statistic) if math.isfinite(float(egr_sp_res.statistic)) else 0.0
    egr_sp_p = float(egr_sp_res.pvalue) if math.isfinite(float(egr_sp_res.pvalue)) else 1.0
    egr_ci_lo, egr_ci_hi, egr_valid_boot = _bootstrap_spearman_ci(
        sim_egr_vec, meas_egr_vec, n_bootstrap=bootstrap, seed=seed
    )
    egr_sp_med_res = spearmanr(sim_egr_vec, meas_egr_med_vec)
    egr_sp_med_rho = float(egr_sp_med_res.statistic) if math.isfinite(float(egr_sp_med_res.statistic)) else 0.0
    egr_kt_res = kendalltau(sim_egr_vec, meas_egr_vec, variant="b")
    egr_kt_tau = float(egr_kt_res.statistic) if math.isfinite(float(egr_kt_res.statistic)) else 0.0
    egr_kt_p = float(egr_kt_res.pvalue) if math.isfinite(float(egr_kt_res.pvalue)) else 1.0

    agreement: Dict[str, Any] = {
        "spearman": {
            "rho": sp_rho,
            "p_value": sp_p,
            "ci_95_low": ci_lo,
            "ci_95_high": ci_hi,
            "valid_bootstrap_samples": valid_boot,
            "median_rho": sp_med_rho,
        },
        "energy_normalized_spearman": {
            "metric": "energy_normalized_glide_ratio_R_over_hE",
            "rho": egr_sp_rho,
            "p_value": egr_sp_p,
            "ci_95_low": egr_ci_lo,
            "ci_95_high": egr_ci_hi,
            "valid_bootstrap_samples": egr_valid_boot,
            "median_rho": egr_sp_med_rho,
        },
        "kendall_tau_b": {
            "tau_b": kt_tau,
            "p_value": kt_p,
        },
        "energy_normalized_kendall_tau_b": {
            "metric": "energy_normalized_glide_ratio_R_over_hE",
            "tau_b": egr_kt_tau,
            "p_value": egr_kt_p,
        },
        "bland_altman_design": _bland_altman(sim_vec, meas_mean_vec),
        "bland_altman_trial": _bland_altman(trial_sim_vec, trial_meas_vec),
        "errors_design": _error_metrics(sim_vec, meas_mean_vec),
        "errors_trial": _error_metrics(trial_sim_vec, trial_meas_vec),
        "composite_score_spearman": comp_corr,
        "elite_vs_reference_design_mannwhitney": elite_vs_ref_design,
        "elite_vs_reference_mannwhitney": elite_vs_ref,
        "elite_vs_reference_design_level_mannwhitney": elite_vs_ref_design,
        "pooled_speed_confounded": bool(pooled_speed_confounded),
        "speed_scaling_bias_ratio": float(np.mean(meas_mean_vec) / max(float(np.mean(sim_vec)), 1.0e-9)),
    }
    return {
        "per_design": per_group,
        "total_trials": int(trial_meas_vec.size),
        "agreement": agreement,
    }


def analyze_trials(
    input_csv: Path,
    *,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Analyze recorded Sim-to-Real flight test CSV stratified by (design_id, launch_speed_class)."""
    by_stratum: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    unique_designs: set[str] = set()
    speed_class_set: set[str] = set()

    with input_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_meas = (row.get("measured_distance_m") or "").strip()
            raw_sim = (row.get("sim_distance_m") or "").strip()
            if not raw_meas or not raw_sim:
                continue
            did = (row.get("design_id") or "").strip()
            if not did:
                continue
            sc = (row.get("launch_speed_class") or "").strip() or "default"
            sim_val = float(raw_sim)
            meas_val = float(raw_meas)
            h_val = float((row.get("launch_height_m") or "").strip() or 1.5)
            if not (math.isfinite(sim_val) and math.isfinite(meas_val) and math.isfinite(h_val)):
                raise ValueError(f"Non-finite numeric value in CSV row for design_id='{did}' ({sc}).")
            rec: Dict[str, Any] = {
                "design_id": did,
                "launch_speed_class": sc,
                "sim_distance_m": sim_val,
                "measured_distance_m": meas_val,
                "launch_height_m": h_val,
            }
            comp_raw = (row.get("sim_composite_score") or "").strip()
            if comp_raw:
                v = float(comp_raw)
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite sim_composite_score for design_id='{did}'.")
                rec["sim_composite_score"] = v
            crash_flag = _parse_flag(row.get("crash_or_roll_divergence") or "")
            if crash_flag is not None:
                rec["crash_or_roll_divergence"] = crash_flag
            ft_raw = (row.get("flight_time_s") or "").strip()
            if ft_raw:
                v = float(ft_raw)
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite flight_time_s for design_id='{did}'.")
                rec["flight_time_s"] = v
            lat_raw = (row.get("lateral_deviation_m") or "").strip()
            if lat_raw:
                v = float(lat_raw)
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite lateral_deviation_m for design_id='{did}'.")
                rec["lateral_deviation_m"] = v
            by_stratum.setdefault((did, sc), []).append(rec)
            unique_designs.add(did)
            speed_class_set.add(sc)

    if len(unique_designs) < 2:
        raise ValueError(
            f"At least 2 designs with recorded measured_distance_m are required for rank correlation (found {len(unique_designs)})."
        )

    speed_classes = sorted(speed_class_set)
    by_speed_class: Dict[str, Dict[str, Any]] = {}
    for sc in speed_classes:
        sc_groups = {did: recs for (did, s), recs in by_stratum.items() if s == sc}
        if len(sc_groups) >= 2:
            by_speed_class[sc] = _summarize_stratum(sc_groups, bootstrap=bootstrap, seed=seed)

    if len(speed_classes) == 1:
        top_summary = by_speed_class[speed_classes[0]]
    else:
        strat_groups = {f"{did}@{sc}": recs for (did, sc), recs in by_stratum.items()}
        top_summary = _summarize_stratum(strat_groups, bootstrap=bootstrap, seed=seed, pooled_speed_confounded=True)
        ag_top = top_summary["agreement"]
        ag_top["raw_pooled_distance_spearman"] = {
            **ag_top["spearman"],
            "simpson_paradox_warning": True,
        }
        # Aggregate energy-normalized glide ratio to independent design-level units (K designs, not 2K strata)
        design_ids = sorted(unique_designs)
        pd_map = top_summary["per_design"]
        d_sim_egr, d_meas_egr_mean, d_meas_egr_med = [], [], []
        for did in design_ids:
            d_entries = [pd_map[f"{did}@{sc}"] for sc in speed_classes if f"{did}@{sc}" in pd_map]
            d_sim_egr.append(float(np.mean([e["sim_energy_glide_ratio"] for e in d_entries])))
            d_meas_egr_mean.append(float(np.mean([e["measured_energy_glide_ratio_mean"] for e in d_entries])))
            d_meas_egr_med.append(float(np.mean([e["measured_energy_glide_ratio_median"] for e in d_entries])))
        d_sim_v = np.asarray(d_sim_egr, dtype=float)
        d_mm_v = np.asarray(d_meas_egr_mean, dtype=float)
        d_md_v = np.asarray(d_meas_egr_med, dtype=float)
        d_sp = spearmanr(d_sim_v, d_mm_v)
        d_sp_rho = float(d_sp.statistic) if math.isfinite(float(d_sp.statistic)) else 0.0
        d_sp_p = float(d_sp.pvalue) if math.isfinite(float(d_sp.pvalue)) else 1.0
        d_ci_lo, d_ci_hi, d_vboot = _bootstrap_spearman_ci(d_sim_v, d_mm_v, n_bootstrap=bootstrap, seed=seed)
        d_sp_med = spearmanr(d_sim_v, d_md_v)
        d_sp_med_rho = float(d_sp_med.statistic) if math.isfinite(float(d_sp_med.statistic)) else 0.0
        d_kt = kendalltau(d_sim_v, d_mm_v, variant="b")
        d_kt_tau = float(d_kt.statistic) if math.isfinite(float(d_kt.statistic)) else 0.0
        d_kt_p = float(d_kt.pvalue) if math.isfinite(float(d_kt.pvalue)) else 1.0
        ag_top["spearman"] = {
            "metric": "energy_normalized_glide_ratio_R_over_hE",
            "unit": "design",
            "design_n": len(design_ids),
            "rho": d_sp_rho,
            "p_value": d_sp_p,
            "ci_95_low": d_ci_lo,
            "ci_95_high": d_ci_hi,
            "valid_bootstrap_samples": d_vboot,
            "median_rho": d_sp_med_rho,
            "simpson_paradox_mitigated": True,
            "pseudoreplication_eliminated": True,
        }
        ag_top["kendall_tau_b"] = {
            "metric": "energy_normalized_glide_ratio_R_over_hE",
            "unit": "design",
            "design_n": len(design_ids),
            "tau_b": d_kt_tau,
            "p_value": d_kt_p,
            "simpson_paradox_mitigated": True,
            "pseudoreplication_eliminated": True,
        }
        ag_top["energy_normalized_spearman"] = dict(ag_top["spearman"])
        ag_top["energy_normalized_kendall_tau_b"] = dict(ag_top["kendall_tau_b"])
        per_sc_rho = {
            sc: float(by_speed_class[sc]["agreement"]["spearman"]["rho"])
            for sc in speed_classes
            if sc in by_speed_class
        }
        rho_vals = list(per_sc_rho.values())
        ag_top["stratified_spearman_summary"] = {
            "per_speed_class_rho": per_sc_rho,
            "mean_within_stratum_rho": float(np.mean(rho_vals)) if rho_vals else 0.0,
            "min_within_stratum_rho": float(np.min(rho_vals)) if rho_vals else 0.0,
            "max_within_stratum_rho": float(np.max(rho_vals)) if rho_vals else 0.0,
        }

    per_design = top_summary["per_design"]
    agreement = top_summary["agreement"]
    sp_rho = agreement["spearman"]["rho"]
    sp_p = agreement["spearman"]["p_value"]
    ci_lo = agreement["spearman"]["ci_95_low"]
    ci_hi = agreement["spearman"]["ci_95_high"]
    sp_med_rho = agreement["spearman"]["median_rho"]
    kt_tau = agreement["kendall_tau_b"]["tau_b"]
    kt_p = agreement["kendall_tau_b"]["p_value"]
    ba_design = agreement["bland_altman_design"]
    err_design = agreement["errors_design"]

    report: Dict[str, Any] = {
        "provenance": {
            **_build_provenance(),
            "input_csv": str(input_csv),
            "bootstrap": int(bootstrap),
            "seed": int(seed),
        },
        "design_count": len(unique_designs),
        "stratum_count": len(per_design),
        "speed_classes": speed_classes,
        "total_trials": int(top_summary["total_trials"]),
        "per_design": per_design,
        "by_speed_class": by_speed_class,
        "agreement": agreement,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    if output_md is not None:
        md_lines = [
            "# A4 Physical Sim-to-Real Flight Test Report",
            "",
            f"- **Git Commit:** `{report['provenance']['git_commit'][:12]}` | **Designs:** `{report['design_count']}` | **Speed Classes:** `{speed_classes}` | **Total Trials:** `{report['total_trials']}` | **Bootstrap:** `{bootstrap}` (seed `{seed}`)",
            "",
            "## Per-Design Summary",
            "",
            "| Design / Stratum | N | Sim Dist (m) | Meas Mean ± SD (m) | Meas Median (IQR) (m) | Eff. Glide D/h0 | Bias (Meas - Sim) (m) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for did, st in per_design.items():
            md_lines.append(
                f"| `{did}` | {st['n_trials']} | {st['sim_distance_m']:.3f} | "
                f"{st['measured_mean_m']:.3f} ± {st['measured_std_m']:.3f} | "
                f"{st['measured_median_m']:.3f} ({st['measured_iqr_m']:.3f}) | "
                f"{st['effective_glide_ratio_mean']:.2f} | "
                f"{st['bias_m']:+.3f} |"
            )
        md_lines.extend(
            [
                "",
                "## Sim-to-Real Statistical Agreement (Design-Level)",
                "",
                f"- **Spearman Rank Correlation:** $\\rho = {sp_rho:.4f}$ ($p = {sp_p:.4g}$, 95% bootstrap CI `[{ci_lo:.4f}, {ci_hi:.4f}]`; median-based $\\rho = {sp_med_rho:.4f}$)",
                f"- **Kendall's $\\tau_b$:** $\\tau_b = {kt_tau:.4f}$ ($p = {kt_p:.4g}$)",
                f"- **Bland-Altman Systematic Bias (Measured - Sim):** `{ba_design['mean_diff_m']:+.4f} m` ± `1.96 × {ba_design['std_diff_m']:.4f} m` (95% LoA `[{ba_design['loa_low_m']:+.4f}, {ba_design['loa_high_m']:+.4f}] m`)",
                f"- **Prediction Errors:** MAE = `{err_design['mae_m']:.4f} m`, RMSE = `{err_design['rmse_m']:.4f} m`, MAPE = `{err_design['mape_pct']:.2f}%`",
                "",
            ]
        )
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text("\n".join(md_lines), encoding="utf-8")

    return report

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="A4 physical Sim-to-Real flight test template generator & statistical analyzer."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser("init-template", help="Generate CSV recording template with HEAD simulation predictions.")
    p_init.add_argument("--output", type=str, required=True, help="Output CSV path.")
    p_init.add_argument("--trials-per-design", type=int, default=10, help="Blank trial rows per design (default: 10).")
    p_init.add_argument("--elites-json", type=str, default=None, help="Optional JSON of additional elite designs.")
    p_init.add_argument(
        "--speed-class",
        type=str,
        choices=("low_6ms", "mid_10ms", "both"),
        default="low_6ms",
        help="Launch speed class for sim_distance_m column (default: low_6ms).",
    )
    p_init.add_argument("--duration", type=float, default=6.0, help="Simulation duration [s] (default: 6.0).")
    p_init.add_argument("--skip-stage4", action="store_true", help="Skip Stage-4 robustness evaluation for fast template generation.")

    p_ana = sub.add_parser("analyze", help="Analyze recorded CSV trials and output JSON + Markdown report.")
    p_ana.add_argument("--input", type=str, required=True, help="Input recorded trials CSV.")
    p_ana.add_argument("--output-json", type=str, default=None, help="Output JSON report path.")
    p_ana.add_argument("--output-md", type=str, default=None, help="Output Markdown report path.")
    p_ana.add_argument("--bootstrap", type=int, default=2000, help="Bootstrap resamples for Spearman 95% CI (default: 2000).")
    p_ana.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "init-template":
        res = init_template(
            Path(args.output),
            trials_per_design=int(args.trials_per_design),
            elites_json=Path(args.elites_json) if args.elites_json else None,
            speed_class=str(args.speed_class),
            duration_s=float(args.duration),
            include_stage4=not bool(args.skip_stage4),
        )
    else:
        res = analyze_trials(
            Path(args.input),
            output_json=Path(args.output_json) if args.output_json else None,
            output_md=Path(args.output_md) if args.output_md else None,
            bootstrap=int(args.bootstrap),
            seed=int(args.seed),
        )
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps(out, indent=2, ensure_ascii=False))
