"""Unit tests for ISS-511: A4 physical Sim-to-Real template generator and statistical analyzer."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from tools.analyze_sim_to_real import CSV_FIELDNAMES, main


def test_init_template_generates_valid_csv_with_positive_sim_distances(tmp_path: Path) -> None:
    """init-template must emit CSV with all 3 reference designs and positive sim_distance_m."""
    out_csv = tmp_path / "sim_to_real_trials.csv"
    res = main(
        [
            "init-template",
            "--output",
            str(out_csv),
            "--trials-per-design",
            "3",
            "--duration",
            "2.0",
            "--skip-stage4",
        ]
    )
    assert out_csv.exists()
    assert res["design_count"] == 3
    assert res["row_count"] == 9

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_FIELDNAMES
        rows = list(reader)

    assert len(rows) == 9
    seen_ids = {r["design_id"] for r in rows}
    assert seen_ids == {"ref_classic_dart", "ref_balanced_glider", "ref_wide_glider"}
    for r in rows:
        assert float(r["sim_distance_m"]) > 0.0
        assert float(r["sim_dist_6ms_m"]) > 0.0
        assert float(r["sim_dist_10ms_m"]) > 0.0
        assert r["measured_distance_m"] == ""


def _write_synthetic_csv(path: Path, pairs: list[tuple[str, float, list[float]]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        writer.writeheader()
        for did, sim_d, meas_list in pairs:
            for idx, m in enumerate(meas_list, start=1):
                writer.writerow(
                    {
                        "design_id": did,
                        "trial_idx": idx,
                        "launch_speed_class": "low_6ms",
                        "sim_distance_m": f"{sim_d:.4f}",
                        "sim_dist_6ms_m": f"{sim_d:.4f}",
                        "sim_dist_10ms_m": f"{sim_d * 1.5:.4f}",
                        "sim_composite_score": "0.8000",
                        "sim_stage4_robustness": "0.7000",
                        "measured_distance_m": f"{m:.4f}",
                        "flight_time_s": "1.50",
                        "lateral_deviation_m": "0.20",
                        "paper_gsm": "100.0",
                        "notes": "",
                    }
                )


def test_analyze_monotonic_constant_bias_and_deterministic_bootstrap(tmp_path: Path) -> None:
    """Verify rho=1.0, tau_b=1.0, Bland-Altman +0.8 m systematic bias, and deterministic CI + JSON/MD output."""
    csv_path = tmp_path / "monotone_bias.csv"
    # Constant +0.8 m systematic bias across 5 designs (each with 3 trials)
    pairs = [
        ("d1", 5.0, [5.8, 5.8, 5.8]),
        ("d2", 7.0, [7.8, 7.8, 7.8]),
        ("d3", 9.0, [9.8, 9.8, 9.8]),
        ("d4", 11.0, [11.8, 11.8, 11.8]),
        ("d5", 13.0, [13.8, 13.8, 13.8]),
    ]
    _write_synthetic_csv(csv_path, pairs)

    out_json_1 = tmp_path / "rep1.json"
    out_md_1 = tmp_path / "rep1.md"
    rep1 = main(
        [
            "analyze",
            "--input",
            str(csv_path),
            "--output-json",
            str(out_json_1),
            "--output-md",
            str(out_md_1),
            "--bootstrap",
            "500",
            "--seed",
            "42",
        ]
    )
    rep2 = main(
        [
            "analyze",
            "--input",
            str(csv_path),
            "--bootstrap",
            "500",
            "--seed",
            "42",
        ]
    )

    ag = rep1["agreement"]
    assert math.isclose(ag["spearman"]["rho"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(ag["kendall_tau_b"]["tau_b"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(ag["bland_altman_design"]["mean_diff_m"], 0.8, abs_tol=1.0e-12)
    assert math.isclose(ag["bland_altman_design"]["std_diff_m"], 0.0, abs_tol=1.0e-12)
    assert math.isclose(ag["errors_design"]["mae_m"], 0.8, abs_tol=1.0e-12)
    assert math.isclose(ag["errors_design"]["rmse_m"], 0.8, abs_tol=1.0e-12)

    # Deterministic bootstrap CI
    assert ag["spearman"]["ci_95_low"] == rep2["agreement"]["spearman"]["ci_95_low"]
    assert ag["spearman"]["ci_95_high"] == rep2["agreement"]["spearman"]["ci_95_high"]

    # JSON & Markdown outputs + provenance
    loaded = json.loads(out_json_1.read_text(encoding="utf-8"))
    assert loaded["design_count"] == 5
    assert loaded["total_trials"] == 15
    assert {"git_commit", "python_version", "numpy_version", "timestamp_utc", "command"}.issubset(
        loaded["provenance"].keys()
    )
    md_text = out_md_1.read_text(encoding="utf-8")
    assert "Spearman Rank Correlation" in md_text
    assert "Bland-Altman Systematic Bias" in md_text
    assert "+0.8000 m" in md_text


def test_analyze_reversed_ranking_yields_minus_one(tmp_path: Path) -> None:
    """Strictly reversed ranking must yield Spearman rho = -1.0 and Kendall tau_b = -1.0."""
    csv_path = tmp_path / "reversed.csv"
    pairs = [
        ("d1", 5.0, [13.0, 13.2, 12.8]),
        ("d2", 7.0, [11.0, 11.1, 10.9]),
        ("d3", 9.0, [9.0, 9.0, 9.0]),
        ("d4", 11.0, [7.0, 7.1, 6.9]),
        ("d5", 13.0, [5.0, 5.2, 4.8]),
    ]
    _write_synthetic_csv(csv_path, pairs)
    rep = main(["analyze", "--input", str(csv_path), "--bootstrap", "300", "--seed", "7"])
    assert math.isclose(rep["agreement"]["spearman"]["rho"], -1.0, abs_tol=1.0e-12)
    assert math.isclose(rep["agreement"]["kendall_tau_b"]["tau_b"], -1.0, abs_tol=1.0e-12)
