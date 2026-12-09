"""Regression tests for Ticket T-05 (SHA-02): Sim-to-Real statistical analyzer.

Verifies:
1. _config_from_dict delegates to ParametricOrigamiConfig.from_dict (80 gsm default, grain_angle_deg preserved).
2. Design-level Mann-Whitney U eliminates trial-level pseudoreplication and reports minimum achievable p-value.
3. Cross-speed aggregation uses energy-normalized dimensionless glide ratio (R / h_E) to prevent Simpson's paradox.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from tools.analyze_sim_to_real import _config_from_dict, analyze_trials


def _write_simpson_and_pseudorep_csv(path: Path) -> None:
    rng = np.random.default_rng(0)
    designs = [
        ("elite_1", 6.0, 8.3, 12.0, 14.3),
        ("elite_2", 8.0, 8.1, 14.0, 14.1),
        ("elite_3", 10.0, 8.2, 16.0, 14.2),
        ("ref_1", 7.0, 8.1, 13.0, 14.1),
        ("ref_2", 9.0, 7.9, 15.0, 13.9),
        ("ref_3", 11.0, 8.0, 17.0, 14.0),
    ]
    rows = []
    for did, s6, m6, s10, m10 in designs:
        for t in range(1, 21):
            rows.append(
                {
                    "design_id": did,
                    "trial_idx": t,
                    "launch_speed_class": "low_6ms",
                    "sim_distance_m": f"{s6:.3f}",
                    "measured_distance_m": f"{m6 + rng.normal(0.0, 0.05):.4f}",
                    "launch_height_m": "1.50",
                }
            )
            rows.append(
                {
                    "design_id": did,
                    "trial_idx": t,
                    "launch_speed_class": "mid_10ms",
                    "sim_distance_m": f"{s10:.3f}",
                    "measured_distance_m": f"{m10 + rng.normal(0.0, 0.05):.4f}",
                    "launch_height_m": "1.50",
                }
            )
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_t05_config_from_dict_preserves_80gsm_default_and_grain_angle() -> None:
    cfg = _config_from_dict({"grain_angle_deg": 90.0})
    assert math.isclose(cfg.paper_gsm, 80.0, abs_tol=1.0e-12)
    assert math.isclose(cfg.grain_angle_deg, 90.0, abs_tol=1.0e-12)


def test_t05_design_level_mannwhitney_eliminates_pseudoreplication(tmp_path: Path) -> None:
    csv_path = tmp_path / "trials.csv"
    _write_simpson_and_pseudorep_csv(csv_path)

    rep = analyze_trials(csv_path, bootstrap=200, seed=42)
    low_ag = rep["by_speed_class"]["low_6ms"]["agreement"]
    low_per_design = rep["by_speed_class"]["low_6ms"]["per_design"]

    mw_design = low_ag.get("elite_vs_reference_design_mannwhitney")
    assert mw_design is not None, "Missing design-level Mann-Whitney U result"
    assert mw_design["unit"] == "design"
    assert mw_design["elite_design_n"] == 3
    assert mw_design["reference_design_n"] == 3
    assert math.isclose(mw_design["min_achievable_two_sided_p"], 0.10, abs_tol=1.0e-12)
    assert mw_design["underpowered_for_alpha_0_05"] is True

    e_meds = [low_per_design[d]["measured_median_m"] for d in ("elite_1", "elite_2", "elite_3")]
    r_meds = [low_per_design[d]["measured_median_m"] for d in ("ref_1", "ref_2", "ref_3")]
    _, expected_p = mannwhitneyu(e_meds, r_meds, alternative="two-sided")
    assert math.isclose(mw_design["p_value"], float(expected_p), abs_tol=1.0e-12)
    assert mw_design["p_value"] >= 0.0999


def test_t05_cross_speed_prevents_simpson_paradox_inflation(tmp_path: Path) -> None:
    csv_path = tmp_path / "trials.csv"
    _write_simpson_and_pseudorep_csv(csv_path)

    rep = analyze_trials(csv_path, bootstrap=200, seed=42)
    rho_6 = rep["by_speed_class"]["low_6ms"]["agreement"]["spearman"]["rho"]
    rho_10 = rep["by_speed_class"]["mid_10ms"]["agreement"]["spearman"]["rho"]
    assert rho_6 < 0.0 and rho_10 < 0.0

    # Top-level cross-speed correlation must use energy-normalized R/h_E and NOT inflate into spurious p < 0.05 positive correlation
    top_sp = rep["agreement"]["spearman"]
    assert top_sp.get("metric") == "energy_normalized_glide_ratio_R_over_hE"
    assert top_sp["rho"] < 0.25
    assert top_sp["p_value"] > 0.05

    strat_summary = rep["agreement"].get("stratified_spearman_summary")
    assert strat_summary is not None
    assert set(strat_summary["per_speed_class_rho"].keys()) == {"low_6ms", "mid_10ms"}
    assert strat_summary["mean_within_stratum_rho"] < 0.0
