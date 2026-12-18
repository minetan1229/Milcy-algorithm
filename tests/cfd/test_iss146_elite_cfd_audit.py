"""Tests for Issue #146 [5-1] Elite vs. Control OpenFOAM CFD audit & reward-hacking tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.verify_elites_with_cfd import (
    analyze_elite_vs_control_cfd,
    prepare_elite_vs_control_audit,
)


def _write_mock_jsonl(manifest: dict, jsonl_path: Path, *, elite_ld_bias: float = 0.0, seed: int = 123) -> None:
    """Create synthetic OpenFOAM runner JSONL matching kilo-code-bot's schema."""
    rng = np.random.default_rng(seed)
    lines = []
    for rec in manifest["cases"]:
        vlm = rec["vlm_pred"]
        cl_noise = float(rng.normal(0.0, 0.004))
        cd_noise = float(rng.normal(0.0, 0.0010))
        cm_noise = float(rng.normal(0.0, 0.0015))
        if rec["group"] == "elite" and elite_ld_bias != 0.0:
            # Simulate VLM over-predicting L/D on elites by inflating true CFD CD
            cfd_cl = max(0.05, float(vlm["cl"]) * (1.0 - 0.5 * elite_ld_bias) + cl_noise)
            cfd_cd = max(0.008, float(vlm["cd"]) * (1.0 + elite_ld_bias) + cd_noise)
        else:
            cfd_cl = max(0.05, float(vlm["cl"]) + cl_noise)
            cfd_cd = max(0.008, float(vlm["cd"]) + cd_noise)
        cfd_cm = float(vlm["cm_pitch"]) + cm_noise
        lines.append(
            json.dumps(
                {
                    "case": rec["case"],
                    "coeffs": {
                        "cl": cfd_cl,
                        "cd": cfd_cd,
                        "cm_pitch": cfd_cm,
                        "converged": 1.0,
                    },
                }
            )
        )
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_prepare_and_analyze_unbiased_audit(tmp_path: Path) -> None:
    """End-to-end strict_v2 elite+control preparation and unbiased reward-hacking test."""
    cfd_dir = tmp_path / "cfd_audit"
    manifest = prepare_elite_vs_control_audit(
        cfd_dir,
        n_elites=4,
        n_controls=4,
        eval_budget=18,
        seed=42,
        strict_v2=True,
        speed_mps=8.0,
        alpha_deg=6.0,
        generate_cases=True,
    )
    assert manifest["n_elites"] == 4
    assert manifest["n_controls"] == 4
    assert len(manifest["cases"]) == 8

    # Verify OpenFOAM cases and calibrated VLM predictions were generated
    for rec in manifest["cases"]:
        assert (Path(rec["case_dir"]) / "system" / "snappyHexMeshDict").exists()
        assert (Path(rec["case_dir"]) / "constant" / "triSurface" / "airframe.stl").exists()
        assert rec["vlm_pred"]["cd"] > 0.0

    # Elites should have higher or equal objective than controls
    elite_min_obj = min(r["objective"] for r in manifest["cases"] if r["group"] == "elite")
    ctrl_max_obj = max(r["objective"] for r in manifest["cases"] if r["group"] == "control")
    assert elite_min_obj >= ctrl_max_obj

    jsonl_path = tmp_path / "unbiased.jsonl"
    _write_mock_jsonl(manifest, jsonl_path, elite_ld_bias=0.0, seed=42)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    report = analyze_elite_vs_control_cfd(
        cfd_dir / "cfd_elite_audit_manifest.json",
        results_jsonl=jsonl_path,
        out_json=out_json,
        out_md=out_md,
        n_permutations=500,
        seed=42,
    )
    assert report["n_elites_paired"] == 4
    assert report["n_controls_paired"] == 4
    assert report["reward_hacking_detected"] is False
    assert report["verdict"] == "no_significant_reward_hacking"
    assert out_json.exists()
    assert out_md.exists()
    assert "Reward-Hacking Bias Test" in out_md.read_text(encoding="utf-8")


def test_detects_reward_hacking_when_elites_inflated(tmp_path: Path) -> None:
    """Statistical tests must flag reward hacking when elites have systematic VLM L/D over-prediction."""
    cfd_dir = tmp_path / "cfd_hack"
    manifest = prepare_elite_vs_control_audit(
        cfd_dir,
        n_elites=5,
        n_controls=5,
        eval_budget=20,
        seed=99,
        strict_v2=True,
        generate_cases=False,
    )
    assert manifest["n_elites"] == 5
    assert manifest["n_controls"] == 5

    jsonl_path = tmp_path / "hacked.jsonl"
    _write_mock_jsonl(manifest, jsonl_path, elite_ld_bias=0.35, seed=11)

    report = analyze_elite_vs_control_cfd(
        cfd_dir / "cfd_elite_audit_manifest.json",
        results_jsonl=jsonl_path,
        n_permutations=1000,
        seed=42,
    )
    assert report["reward_hacking_detected"] is True
    assert report["verdict"] == "reward_hacking_detected"
    ld_signed = report["signed_error_tests_vlm_minus_cfd"]["ld"]
    assert ld_signed["mean_diff_elite_minus_control"] > 0.0
    assert ld_signed["mannwhitney_p"] < 0.05
    assert ld_signed["perm_p"] < 0.05


def test_ld_rel_near_zero_cfd_ld_does_not_explode(tmp_path: Path) -> None:
    """Near-zero CFD L/D on a control airframe must not blow up ld_rel mean/Welch stats."""
    cfd_dir = tmp_path / "cfd_zero_ld"
    manifest = prepare_elite_vs_control_audit(
        cfd_dir,
        n_elites=3,
        n_controls=3,
        eval_budget=15,
        seed=42,
        strict_v2=True,
        generate_cases=False,
    )
    jsonl_path = tmp_path / "zero_ld.jsonl"
    lines = []
    first_ctrl = True
    for rec in manifest["cases"]:
        vlm = rec["vlm_pred"]
        cl = float(vlm["cl"])
        cd = max(0.01, float(vlm["cd"]))
        cm = float(vlm["cm_pitch"])
        if rec["group"] == "control" and first_ctrl:
            cl = 1.0e-8  # simulates near-zero CFD L/D outlier
            first_ctrl = False
        lines.append(json.dumps({"case": rec["case"], "coeffs": {"cl": cl, "cd": cd, "cm_pitch": cm, "converged": 1.0}}))
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_md = tmp_path / "zero_ld.md"
    report = analyze_elite_vs_control_cfd(
        cfd_dir / "cfd_elite_audit_manifest.json",
        results_jsonl=jsonl_path,
        out_md=out_md,
        n_permutations=200,
        seed=42,
    )
    ctrl_ld_rel_mean = abs(report["signed_error_tests_vlm_minus_cfd"]["ld_rel"]["control_mean"])
    assert ctrl_ld_rel_mean < 100.0
    md_text = out_md.read_text(encoding="utf-8")
    assert "Elite Med" in md_text and "Control Med" in md_text
