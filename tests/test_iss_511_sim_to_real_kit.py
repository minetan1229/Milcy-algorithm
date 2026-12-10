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


def test_iss406_stratified_both_speed_classes_and_section4_metrics(tmp_path: Path) -> None:
    """ISS-406: --speed-class both must stratify by (design_id, launch_speed_class) with zero false std, and compute §4 metrics."""
    import inspect
    from tools.analyze_sim_to_real import analyze_trials, init_template

    # 1. Defaults match §4 protocol (trials_per_design=10, duration_s=6.0)
    sig = inspect.signature(init_template)
    assert sig.parameters["trials_per_design"].default == 10
    assert sig.parameters["duration_s"].default == 6.0

    # 2. Zero-error synthetic trials across both speed classes must have measured_std_m == 0.0 (no cross-speed pooling)
    csv_both = tmp_path / "both_classes.csv"
    init_template(csv_both, trials_per_design=2, speed_class="both", duration_s=2.0, include_stage4=False)
    with csv_both.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["measured_distance_m"] = r["sim_distance_m"]
    with csv_both.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rep = analyze_trials(csv_both, bootstrap=100, seed=42)
    assert rep["design_count"] == 3
    assert rep["stratum_count"] == 6
    assert rep["speed_classes"] == ["low_6ms", "mid_10ms"]
    assert set(rep["by_speed_class"].keys()) == {"low_6ms", "mid_10ms"}
    for skey, st in rep["per_design"].items():
        assert math.isclose(st["measured_std_m"], 0.0, abs_tol=1.0e-12), f"False pooling std on {skey}"
        assert st["n_trials"] == 2
        assert math.isclose(st["effective_glide_ratio_mean"], st["measured_mean_m"] / 1.5, rel_tol=1.0e-6)

    # 3. §4 metrics: effective glide ratio D/h0, crash/roll divergence rate, composite_score Spearman, elite vs ref Mann-Whitney U
    csv_s4 = tmp_path / "section4.csv"
    with csv_s4.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDNAMES))
        w.writeheader()
        spec = [
            ("ref_dart", 6.0, 0.40, [6.0, 6.2, 5.8], [1, 0, 0]),
            ("ref_glider", 9.0, 0.70, [9.0, 9.1, 8.9], [0, 0, 0]),
            ("elite_top", 12.0, 1.10, [12.0, 12.4, 12.2], [0, 0, 0]),
        ]
        for did, sim_d, comp, meas_list, crashes in spec:
            for idx, (m, cf) in enumerate(zip(meas_list, crashes), start=1):
                w.writerow(
                    {
                        "design_id": did,
                        "trial_idx": idx,
                        "launch_speed_class": "low_6ms",
                        "sim_distance_m": f"{sim_d:.4f}",
                        "sim_dist_6ms_m": f"{sim_d:.4f}",
                        "sim_dist_10ms_m": f"{sim_d * 1.4:.4f}",
                        "sim_composite_score": f"{comp:.4f}",
                        "sim_stage4_robustness": "0.6000",
                        "measured_distance_m": f"{m:.4f}",
                        "flight_time_s": "1.80",
                        "lateral_deviation_m": "0.15",
                        "paper_gsm": "100.0",
                        "launch_height_m": "1.50",
                        "crash_or_roll_divergence": str(cf),
                        "notes": "",
                    }
                )
    rep_s4 = analyze_trials(csv_s4, bootstrap=100, seed=42)
    assert rep_s4["per_design"]["ref_dart"]["crash_or_roll_divergence_count"] == 1
    assert math.isclose(rep_s4["per_design"]["ref_dart"]["crash_or_roll_divergence_rate"], 1.0 / 3.0, abs_tol=1.0e-9)
    assert math.isclose(rep_s4["per_design"]["elite_top"]["effective_glide_ratio_median"], 12.2 / 1.5, rel_tol=1.0e-6)
    cs = rep_s4["agreement"]["composite_score_spearman"]
    assert cs is not None and math.isclose(cs["rho"], 1.0, abs_tol=1.0e-12)
    mw = rep_s4["agreement"]["elite_vs_reference_mannwhitney"]
    assert mw is not None and mw["elite_n"] == 3.0 and mw["reference_n"] == 6.0 and mw["p_value"] < 0.05
