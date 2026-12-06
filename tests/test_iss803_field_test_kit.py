"""Regression tests for ISS-803: A4 80gsm field-test kit generation and Sim-to-Real statistical analysis."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from tools.prepare_field_test_kit import (
    CSV_COLUMNS,
    analyze_field_test_results,
    prepare_field_test_kit,
)


def test_iss803_prepare_field_test_kit_exports_5_pure_80gsm_planes_and_50_rows(tmp_path: Path) -> None:
    """--prepare must export 5 valid pure-80gsm 0g-ballast uncut planes, PNGs, 50-row CSV, and protocol."""
    kit_dir = tmp_path / "kit"
    manifest = prepare_field_test_kit(
        output_dir=kit_dir,
        iterations=2,
        seed=42,
        duration_s=2.0,
        throws_per_plane=10,
        dpi=72,
        render_sheets=True,
    )

    assert manifest["paper_gsm"] == 80.0
    assert manifest["nose_ballast_g"] == 0.0
    assert len(manifest["planes"]) == 5

    for entry in manifest["planes"]:
        assert entry["paper_gsm"] == 80.0
        assert entry["nose_ballast_g"] == 0.0
        assert entry["elevon_slit_gap_mm"] == 0.0
        assert abs(entry["mass_g"] - 4.9896) < 0.01
        assert (kit_dir / entry["candidate_json"]).exists()
        assert (kit_dir / entry["fullsize_pattern_png"]).exists()
        assert (kit_dir / entry["manual_page2_png"]).exists()
        cand_data = json.loads((kit_dir / entry["candidate_json"]).read_text(encoding="utf-8"))
        assert "simulation_predictions" in cand_data

    # Verify 50-row CSV template and exact column headers
    csv_path = kit_dir / "field_test_log_template.csv"
    assert csv_path.exists()
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == CSV_COLUMNS
    assert len(rows) == 51  # 1 header + 50 throw rows

    # Verify protocol markdown
    proto = (kit_dir / "FIELD_TEST_PROTOCOL.md").read_text(encoding="utf-8")
    assert "80 g/m²" in proto
    assert "grain_angle_deg = 0°" in proto
    assert "1.5 m" in proto
    assert "100%" in proto


def test_iss803_analyze_field_test_results_spearman_mae_rmse_and_dirty_csv_resilience(tmp_path: Path) -> None:
    """--analyze must compute exact Spearman rho / MAE / RMSE and gracefully skip missing or malformed rows."""
    kit_dir = tmp_path / "kit_analyze"
    manifest = prepare_field_test_kit(
        output_dir=kit_dir,
        iterations=0,
        seed=42,
        duration_s=2.0,
        throws_per_plane=4,
        render_sheets=False,
    )

    # Create synthetic CSV with known constant offset (+0.50m distance, +0.20s time) + 3 corrupted rows
    filled_csv = kit_dir / "filled.csv"
    with filled_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(CSV_COLUMNS))
        for p in manifest["planes"]:
            d_obs = float(p["pred_distance_m"]) + 0.50
            t_obs = float(p["pred_flight_time_s"]) + 0.20
            for idx in range(1, 5):
                writer.writerow([p["plane_id"], idx, "1.5", "0.0", f"{d_obs:.4f}", f"{t_obs:.4f}", "0", "clean"])
        # Inject dirty rows: empty distance, NaN, negative distance, unknown plane
        writer.writerow([manifest["planes"][0]["plane_id"], 5, "1.5", "0.0", "", "2.0", "0", "missing"])
        writer.writerow([manifest["planes"][0]["plane_id"], 6, "1.5", "0.0", "nan", "2.0", "0", "nan"])
        writer.writerow([manifest["planes"][0]["plane_id"], 7, "1.5", "0.0", "-1.0", "2.0", "1", "neg"])
        writer.writerow(["unknown_plane", 1, "1.5", "0.0", "10.0", "2.5", "0", "unknown"])

    res = analyze_field_test_results(filled_csv, kit_dir / "manifest.json")
    assert res["valid_rows"] == 20
    assert res["skipped_rows"] == 4
    assert res["spearman_distance_rho"] is not None
    assert math.isclose(res["spearman_distance_rho"], 1.0, abs_tol=1e-9)
    assert res["spearman_distance_pvalue"] is not None and res["spearman_distance_pvalue"] < 0.05
    assert math.isclose(res["distance_mae_m"], 0.50, abs_tol=1e-4)
    assert math.isclose(res["distance_rmse_m"], 0.50, abs_tol=1e-4)
    assert math.isclose(res["flight_time_mae_s"], 0.20, abs_tol=1e-4)
    assert math.isclose(res["flight_time_rmse_s"], 0.20, abs_tol=1e-4)
    assert "Spearman" in res["markdown"]
    assert "Aggregate Sim-to-Real Metrics" in res["markdown"]
