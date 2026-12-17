"""Regression tests for Issue #176 / #87 Phase 3 OpenFOAM CFD pipeline."""

from __future__ import annotations

from pathlib import Path

from tools.run_iss176_phase3_cfd_pipeline import (
    audit_phase3_results,
    evaluate_x_ac_sensitivity,
    generate_phase3_suite,
)


def test_phase3_pipeline_generates_15_calibration_plus_3_thickness_cases(tmp_path: Path) -> None:
    manifest = generate_phase3_suite(
        tmp_path / "phase3_out",
        wall_model="all_yplus_sst",
        openfoam_flavor="esi",
        thickness_m=0.0002,
        include_thickness_sensitivity=True,
        end_time=200.0,
    )
    assert manifest["n_calibration_cases"] == 15
    assert manifest["n_cases"] == 18
    manifest_file = tmp_path / "phase3_out" / "phase3_manifest.json"
    assert manifest_file.is_file()
    for entry in manifest["cases"]:
        cdir = Path(entry["case_dir"])
        assert (cdir / "system" / "controlDict").is_file()
        assert (cdir / "Allrun").is_file()
        assert Path(entry["stl_path"]).is_file()

    # Before OpenFOAM execution, audit must fail closed (ready_for_recalibration=False)
    rep = audit_phase3_results(manifest_file)
    assert rep["total_cases"] == 18
    assert rep["passed_mesh"] == 0
    assert rep["ready_for_recalibration"] is False


def test_phase3_pipeline_low_re_lm_preset_and_x_ac_sensitivity(tmp_path: Path) -> None:
    manifest = generate_phase3_suite(
        tmp_path / "phase3_lm",
        wall_model="low_re_lm",
        openfoam_flavor="foundation12",
        thickness_m=0.0002,
        include_thickness_sensitivity=False,
        end_time=200.0,
    )
    assert manifest["n_cases"] == 15
    assert manifest["preset"]["turbulence_model"] == "kOmegaSSTLM"
    assert manifest["preset"]["yplus_max_gate"] == 1.5

    sens = evaluate_x_ac_sensitivity(delta_x_ac=0.01)
    assert sens["scores"]["nominal"] > 0.0
