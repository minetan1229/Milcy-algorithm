"""Regression tests for T-10 (SHA-06): Simpson's paradox stratification, design-level MWU, and 80gsm config."""

import csv
import math
from pathlib import Path

from tools.analyze_sim_to_real import CSV_FIELDNAMES, _config_from_dict, analyze_trials


def test_t10_config_from_dict_defaults_to_80gsm_and_preserves_fields() -> None:
    """SHA-06: _config_from_dict must default to 80.0gsm, preserve grain_angle_deg, and convert fold_angles_deg to tuple."""
    cfg = _config_from_dict({
        "nose": {"fold_count": 4, "fold_angles_deg": [180.0, -180.0]},
        "grain_angle_deg": 45.0,
    })
    assert math.isclose(cfg.paper_gsm, 80.0)
    assert math.isclose(cfg.grain_angle_deg, 45.0)
    assert isinstance(cfg.nose.fold_angles_deg, tuple)


def test_t10_stratified_spearman_prevents_simpsons_paradox(tmp_path: Path) -> None:
    """SHA-06: When both speed classes have rho=-1.0, top-level agreement must not report positive rho."""
    csv_path = tmp_path / "simpson.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        # 4 designs x 2 speed classes, reversed rank within each speed class
        for i, did in enumerate(["ref_a", "ref_b", "elite_c", "elite_d"]):
            for sc, sim_d, meas_d in [
                ("low_6ms", 5.0 + i, 8.0 - i),
                ("mid_10ms", 12.0 + i, 15.0 - i),
            ]:
                w.writerow({
                    "design_id": did,
                    "trial_idx": 1,
                    "launch_speed_class": sc,
                    "sim_distance_m": f"{sim_d:.2f}",
                    "sim_dist_6ms_m": "5.0",
                    "sim_dist_10ms_m": "12.0",
                    "sim_composite_score": "0.5",
                    "sim_stage4_robustness": "0.5",
                    "measured_distance_m": f"{meas_d:.2f}",
                    "flight_time_s": "1.5",
                    "lateral_deviation_m": "0.1",
                    "paper_gsm": "80.0",
                    "launch_height_m": "1.5",
                    "crash_or_roll_divergence": "0",
                    "notes": "",
                })

    rep = analyze_trials(csv_path, bootstrap=50, seed=42)
    assert rep["by_speed_class"]["low_6ms"]["agreement"]["spearman"]["rho"] < -0.99
    assert rep["by_speed_class"]["mid_10ms"]["agreement"]["spearman"]["rho"] < -0.99
    assert rep["agreement"]["spearman"]["rho"] < -0.99
    assert rep["agreement"]["spearman"]["stratified_within_speed_class"] is True
    mw_design = rep["agreement"]["elite_vs_reference_design_mannwhitney"]
    assert mw_design is not None
    assert mw_design["elite_n"] == 2.0
    assert mw_design["reference_n"] == 2.0
