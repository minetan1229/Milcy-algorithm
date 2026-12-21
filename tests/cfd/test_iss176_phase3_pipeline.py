"""Regression tests for Issue #176 / #87 Phase 3 OpenFOAM CFD pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tools.run_iss176_phase3_cfd_pipeline import (
    audit_phase3_results,
    calibrate_from_phase3_manifest,
    evaluate_x_ac_sensitivity,
    generate_phase3_suite,
)


def _write_mock_openfoam_outputs(
    case_dir: Path,
    *,
    yplus_max: float = 12.0,
    skewness: float = 2.1,
    cl: float = 0.22,
    cd: float = 0.035,
    cm_pitch: float = -0.015,
) -> None:
    (case_dir / "log.checkMesh").write_text(
        f"Mesh non-orthogonality Max: 48.0 average: 9.5\nMax skewness = {skewness} OK.\nMesh OK.\n",
        encoding="utf-8",
    )
    yp_dir = case_dir / "postProcessing" / "yPlus" / "500"
    yp_dir.mkdir(parents=True, exist_ok=True)
    (yp_dir / "yPlus.dat").write_text(
        f"# Time patch min max average\n500 airframe 0.05 {yplus_max} 1.40\n",
        encoding="utf-8",
    )
    fc_dir = case_dir / "postProcessing" / "forceCoeffs" / "0"
    fc_dir.mkdir(parents=True, exist_ok=True)
    rows = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    for t in range(485, 501):
        rows.append(f"{t} {cd} 0.0 {cl} 0.0 {cm_pitch} 0.0")
    (fc_dir / "coefficient.dat").write_text("\n".join(rows) + "\n", encoding="utf-8")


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
        allrun = (cdir / "Allrun").read_text(encoding="utf-8")
        assert "-postProcess -func yPlus -latestTime" in allrun
        assert Path(entry["stl_path"]).is_file()
        bm_txt = (cdir / "system" / "blockMeshDict").read_text(encoding="utf-8")
        m_bm = re.search(r"\((\d+)\s+(\d+)\s+(\d+)\)", bm_txt)
        assert m_bm is not None
        bm_cells = int(m_bm.group(1)) * int(m_bm.group(2)) * int(m_bm.group(3))
        assert bm_cells <= 250_000, f"Background blockMesh bloated to {bm_cells} cells for {entry['case_name']}"

    # Before OpenFOAM execution, audit must fail closed (ready_for_recalibration=False)
    rep = audit_phase3_results(manifest_file)
    assert rep["total_cases"] == 18
    assert rep["passed_mesh"] == 0
    assert rep["ready_for_recalibration"] is False
    with pytest.raises(RuntimeError, match="ready_for_recalibration=False"):
        calibrate_from_phase3_manifest(manifest_file, write_config=False)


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
    allrun0 = (Path(manifest["cases"][0]["case_dir"]) / "Allrun").read_text(encoding="utf-8")
    assert "foamPostProcess -solver incompressibleFluid -func yPlus -latestTime" in allrun0

    sens = evaluate_x_ac_sensitivity(delta_x_ac=0.01)
    assert sens["scores"]["nominal"] > 0.0


def test_phase3_audit_and_calibration_on_valid_outputs(tmp_path: Path) -> None:
    manifest = generate_phase3_suite(
        tmp_path / "phase3_cal",
        wall_model="all_yplus_sst",
        openfoam_flavor="esi",
        thickness_m=0.0002,
        include_thickness_sensitivity=False,
        end_time=500.0,
    )
    manifest_file = tmp_path / "phase3_cal" / "phase3_manifest.json"
    for idx, entry in enumerate(manifest["cases"]):
        a_rad = float(entry["alpha_deg"]) * 0.017453292519943295
        _write_mock_openfoam_outputs(
            Path(entry["case_dir"]),
            yplus_max=18.5,
            skewness=2.2,
            cl=0.08 + 1.6 * a_rad,
            cd=0.018 + 0.35 * a_rad * a_rad,
            cm_pitch=-0.012 - 0.15 * a_rad + 1e-4 * idx,
        )

    rep = audit_phase3_results(manifest_file)
    assert rep["passed_mesh"] == 15
    assert rep["passed_yplus"] == 15
    assert rep["parsed_forces"] == 15
    assert rep["ready_for_recalibration"] is True

    # Calibration must succeed in dry-run (no production overwrite) and emit finite metrics
    out_report = tmp_path / "phase3_cal_report.json"
    cal_rep = calibrate_from_phase3_manifest(manifest_file, write_config=False, output_report_path=out_report)
    assert cal_rep["total_cfd_cases"] == 15
    assert out_report.is_file()
    saved = json.loads(out_report.read_text(encoding="utf-8"))
    assert saved["after_cfd_fitted"]["cl_rmse"] >= 0.0

    # High skewness (> 4.0) or excessive y+ must fail audit
    (Path(manifest["cases"][0]["case_dir"]) / "log.checkMesh").write_text(
        "Mesh non-orthogonality Max: 48.0 average: 9.5\nMax skewness = 4.5\nMesh OK.\n",
        encoding="utf-8",
    )
    bad_rep = audit_phase3_results(manifest_file)
    assert bad_rep["passed_mesh"] == 14
    assert bad_rep["ready_for_recalibration"] is False


def test_phase3_mpi_ranks_and_mesh_quality_controls(tmp_path: Path) -> None:
    manifest = generate_phase3_suite(
        tmp_path / "phase3_mpi",
        wall_model="all_yplus_sst",
        openfoam_flavor="esi",
        thickness_m=0.0002,
        include_thickness_sensitivity=False,
        end_time=100.0,
        surface_refinement_level=7,
        n_cells_between_levels=2,
        mpi_ranks=8,
    )
    assert manifest["mpi_ranks"] == 8
    assert manifest["n_cells_between_levels"] == 2
    cdir = Path(manifest["cases"][0]["case_dir"])
    snappy = (cdir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "nCellsBetweenLevels 2;" in snappy
    assert "minTetQuality 1e-9;" in snappy
    assert "minFaceWeight 0.06;" in snappy
    decomp = (cdir / "system" / "decomposeParDict").read_text(encoding="utf-8")
    assert "numberOfSubdomains 8;" in decomp
    allrun = (cdir / "Allrun").read_text(encoding="utf-8")
    assert "mpirun -np 8" in allrun
    assert "-parallel" in allrun



def test_allrun_foundation12_mpi_uses_reconstructpar_and_mesh_marker(tmp_path: Path) -> None:
    from milcy.cfd.openfoam_case import generate_openfoam_case

    stl = tmp_path / "dummy.stl"
    stl.write_text("solid s\nendsolid s\n", encoding="utf-8")
    of12_dir = tmp_path / "of12_mpi"
    esi_dir = tmp_path / "esi_mpi"
    generate_openfoam_case(
        stl_path=stl,
        case_dir=of12_dir,
        speed_mps=8.0,
        alpha_deg=4.0,
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.04,
        ref_chord_m=0.25,
        openfoam_flavor="foundation12",
        mpi_ranks=4,
    )
    generate_openfoam_case(
        stl_path=stl,
        case_dir=esi_dir,
        speed_mps=8.0,
        alpha_deg=4.0,
        cg_m=(0.0, 0.0, 0.0),
        ref_area_m2=0.04,
        ref_chord_m=0.25,
        openfoam_flavor="esi",
        mpi_ranks=4,
    )
    of12_allrun = (of12_dir / "Allrun").read_text(encoding="utf-8")
    esi_allrun = (esi_dir / "Allrun").read_text(encoding="utf-8")
    assert "reconstructPar -constant -noFields" in of12_allrun
    assert "reconstructParMesh" not in of12_allrun
    assert "reconstructParMesh -constant" in esi_allrun
    assert "constant/polyMesh/.milcy_mesh_complete" in of12_allrun
    assert "constant/polyMesh/faces" not in of12_allrun
    assert "touch .milcy_run_complete" in of12_allrun


def test_invalidate_stale_case_outputs_clears_changed_fingerprint(tmp_path: Path) -> None:
    from tools.run_iss176_phase3_cfd_pipeline import (
        _case_config_fingerprint,
        _invalidate_stale_case_outputs,
    )

    cdir = tmp_path / "case1"
    (cdir / "constant" / "polyMesh").mkdir(parents=True)
    (cdir / "postProcessing" / "forceCoeffs" / "0").mkdir(parents=True)
    (cdir / "constant" / "polyMesh" / ".milcy_mesh_complete").write_text("", encoding="utf-8")
    (cdir / "postProcessing" / "forceCoeffs" / "0" / "coefficient.dat").write_text("1 0.5 0.1\n", encoding="utf-8")
    (cdir / "log.checkMesh").write_text("Mesh OK.\n", encoding="utf-8")
    (cdir / ".milcy_run_complete").write_text("", encoding="utf-8")

    fp7 = _case_config_fingerprint(
        design="d", thickness_m=2e-4, alpha_deg=4.0, speed_mps=8.0,
        surface_refinement_level=7, block_mesh_scale=1.0,
        openfoam_flavor="esi", turbulence_model="kOmegaSST",
        target_yplus=1.0, n_cells_between_levels=3, mpi_ranks=1,
        end_time=400.0, use_csg_union=True,
    )
    fp8 = _case_config_fingerprint(
        design="d", thickness_m=2e-4, alpha_deg=4.0, speed_mps=8.0,
        surface_refinement_level=8, block_mesh_scale=1.0,
        openfoam_flavor="esi", turbulence_model="kOmegaSST",
        target_yplus=1.0, n_cells_between_levels=3, mpi_ranks=1,
        end_time=400.0, use_csg_union=True,
    )
    assert fp7 != fp8
    _invalidate_stale_case_outputs(cdir, fp7)
    assert not (cdir / "constant" / "polyMesh").exists()
    assert not (cdir / "postProcessing").exists()
    assert not (cdir / ".milcy_run_complete").exists()
    assert (cdir / ".milcy_case_fingerprint").read_text(encoding="utf-8").strip() == fp7
