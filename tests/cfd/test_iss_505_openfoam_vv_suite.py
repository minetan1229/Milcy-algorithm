"""Unit tests for ISS-505: multi-core OpenFOAM V&V and low-AR calibration suite runner."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from milcy.origami.adapter import OrigamiAdapter
from tools.run_openfoam_vv_suite import (
    compute_asme_gci,
    factorize_3d,
    low_ar_suite,
    openfoam_env,
    run_suite,
    write_decompose_par_dict,
)


def test_low_ar_suite_tier0_valid_and_target_ar_bands() -> None:
    """Both low-AR portrait-A4 airframes must pass Tier-0 and land in [0.65, 0.75] and [0.76, 0.88]."""
    suite = low_ar_suite()
    assert len(suite) == 2

    adapter = OrigamiAdapter()
    measured_ars = []
    for cid, cfg, sweeps in suite:
        assert len(sweeps) == 3
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        assert cand.geometry is not None
        assert cand.metadata.get("tier0_valid") is True, f"{cid} failed Tier-0: {cand.metadata.get('tier0_reasons')}"
        s_ref = float(cand.geometry.planform_area_m2 or cand.geometry.wing_area_m2)
        b_ref = float(cand.geometry.wingspan_m)
        ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)
        measured_ars.append(ar)

    measured_ars.sort()
    assert 0.65 <= measured_ars[0] <= 0.75, f"Expected first low-AR airframe in [0.65, 0.75], got {measured_ars[0]:.4f}"
    assert 0.76 <= measured_ars[1] <= 0.88, f"Expected second low-AR airframe in [0.76, 0.88], got {measured_ars[1]:.4f}"


def test_compute_asme_gci_monotonic_second_order_and_oscillatory() -> None:
    """Verify Celik (2008) fixed-point p_obs=2.000 on analytic O(h^2) data and oscillatory R<0 handling."""
    # Analytic 2nd-order monotonic convergence: f(h) = f0 + C * h^2
    f0 = 0.0310
    c_err = 0.020
    h1 = 0.10
    r21 = 1.35
    r32 = 1.40
    h2 = h1 * r21
    h3 = h2 * r32

    res = compute_asme_gci(
        f_coarse=f0 + c_err * (h3 ** 2),
        f_medium=f0 + c_err * (h2 ** 2),
        f_fine=f0 + c_err * (h1 ** 2),
        r32=r32,
        r21=r21,
    )
    assert res["convergence_type"] == "monotonic"
    assert res["p_obs"] is not None
    assert math.isclose(float(res["p_obs"]), 2.0, abs_tol=1.0e-3), f"Expected p_obs~2.0, got {res['p_obs']}"
    assert math.isclose(float(res["Fs"]), 1.25, abs_tol=1.0e-12)
    assert math.isclose(float(res["extrapolated_fine"]), f0, abs_tol=1.0e-5)

    # Oscillatory convergence (R < 0): must flag oscillatory and apply conservative Fs = 3.0
    osc = compute_asme_gci(
        f_coarse=0.02828,
        f_medium=0.03123,
        f_fine=0.03102,
        r32=1.5181,
        r21=1.32,
    )
    assert osc["convergence_type"] == "oscillatory"
    assert float(osc["R"]) < 0.0
    assert math.isclose(float(osc["Fs"]), 3.0, abs_tol=1.0e-12)
    assert osc["p_obs"] is None


def test_factorize_3d_and_decompose_par_dict_products(tmp_path: Path) -> None:
    """Hierarchical decomposition must factorize np in {2,4,8,12,16} with nx*ny*nz == np."""
    for np_ranks in (2, 4, 8, 12, 16):
        nx, ny, nz = factorize_3d(np_ranks)
        assert nx >= ny >= nz >= 1
        assert nx * ny * nz == np_ranks

        c_dir = tmp_path / f"np_{np_ranks}"
        dp = write_decompose_par_dict(c_dir, np_ranks)
        txt = dp.read_text(encoding="utf-8")
        assert f"numberOfSubdomains {np_ranks};" in txt
        assert "method          hierarchical;" in txt
        m = re.search(r"n\s+\((\d+)\s+(\d+)\s+(\d+)\);", txt)
        assert m is not None
        assert int(m.group(1)) * int(m.group(2)) * int(m.group(3)) == np_ranks
        assert "order           xyz;" in txt

    scotch_dp = write_decompose_par_dict(tmp_path / "np_scotch", 8, method="scotch")
    scotch_txt = scotch_dp.read_text(encoding="utf-8")
    assert "numberOfSubdomains 8;" in scotch_txt
    assert "method          scotch;" in scotch_txt


def test_dry_run_all_tasks_np16_generates_dicts(tmp_path: Path) -> None:
    """--dry-run --tasks all --np 16 must generate all case dicts including hierarchical decomposeParDict."""
    work_dir = tmp_path / "of_vv_dry"
    vv_out = tmp_path / "cfd_vv_report.json"
    cal_out = tmp_path / "openfoam_calibration_report.json"

    summary = run_suite(
        [
            "--tasks",
            "all",
            "--work-dir",
            str(work_dir),
            "--np",
            "16",
            "--dry-run",
            "--output-vv",
            str(vv_out),
            "--calibration-report",
            str(cal_out),
            "--no-write-config",
        ]
    )
    assert summary["dry_run"] is True
    assert summary["np"] == 16
    assert summary["decomp_method"] == "hierarchical"
    assert set(summary["results"].keys()) == {"yplus", "gci", "pimple", "low_ar"}

    # 1. yplus case: enhanced layer settings + hierarchical decomposeParDict(16)
    yplus_dir = work_dir / "yplus" / "grid_yplus_refined"
    shm_yplus = (yplus_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "featureAngle 120;" in shm_yplus
    assert "minThickness 5e-06;" in shm_yplus
    assert "maxThicknessToMedialRatio 0.5;" in shm_yplus
    assert "nSurfaceLayers 14;" in shm_yplus
    assert "level (6 7);" in shm_yplus
    decomp_yplus = (yplus_dir / "system" / "decomposeParDict").read_text(encoding="utf-8")
    assert "numberOfSubdomains 16;" in decomp_yplus
    assert "method          hierarchical;" in decomp_yplus
    assert "n               (4 2 2);" in decomp_yplus
    assert "order           xyz;" in decomp_yplus

    # 2. GCI 3-grid cases
    for name, res_str, lvl_str, lay_str in (
        ("grid_coarse_asme", "(36 24 24)", "level (4 5);", "nSurfaceLayers 8;"),
        ("grid_medium_asme", "(50 34 34)", "level (5 6);", "nSurfaceLayers 12;"),
        ("grid_fine_asme", "(68 46 46)", "level (6 7);", "nSurfaceLayers 14;"),
    ):
        g_dir = work_dir / "gci" / name
        assert res_str in (g_dir / "system" / "blockMeshDict").read_text(encoding="utf-8")
        shm_txt = (g_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
        assert lvl_str in shm_txt
        assert lay_str in shm_txt
        assert "numberOfSubdomains 16;" in (g_dir / "system" / "decomposeParDict").read_text(encoding="utf-8")

    # 3. pimpleFoam case
    pimple_dir = work_dir / "pimple" / "a12_pimple"
    cd_pimple = (pimple_dir / "system" / "controlDict").read_text(encoding="utf-8")
    fvs_pimple = (pimple_dir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "application     pimpleFoam;" in cd_pimple
    assert "endTime         0.2;" in cd_pimple
    assert "maxCo           5;" in cd_pimple
    assert "nOuterCorrectors 3;" in fvs_pimple
    assert "numberOfSubdomains 16;" in (pimple_dir / "system" / "decomposeParDict").read_text(encoding="utf-8")

    # 4. low_ar 2 airframes x (_mesh_template + 3 sweeps)
    for cid in ("cal_low_ar_dart_070", "cal_low_ar_dart_080"):
        base = work_dir / "low_ar" / cid
        assert (base / "_mesh_template" / "system" / "decomposeParDict").exists()
        for sub in ("u6_a+4", "u8_a+8", "u10_a+4"):
            d_txt = (base / sub / "system" / "decomposeParDict").read_text(encoding="utf-8")
            assert "numberOfSubdomains 16;" in d_txt


def test_live_openfoam_blockmesh_and_decompose_par(tmp_path: Path) -> None:
    """On OpenFOAM-installed hosts, blockMesh -> decomposePar -force must succeed with default hierarchical method."""
    if shutil.which("blockMesh") is None or shutil.which("decomposePar") is None:
        pytest.skip("OpenFOAM blockMesh/decomposePar not available in PATH")

    work_dir = tmp_path / "of_live_decomp"
    run_suite(
        [
            "--tasks",
            "yplus",
            "--work-dir",
            str(work_dir),
            "--np",
            "2",
            "--dry-run",
            "--no-write-config",
        ]
    )
    case_dir = work_dir / "yplus" / "grid_yplus_refined"
    env = openfoam_env()

    bm = subprocess.run(["blockMesh"], cwd=case_dir, env=env, capture_output=True, text=True)
    assert bm.returncode == 0, f"blockMesh failed:\n{bm.stderr}\n{bm.stdout}"

    dp = subprocess.run(["decomposePar", "-force"], cwd=case_dir, env=env, capture_output=True, text=True)
    assert dp.returncode == 0, f"decomposePar -force failed:\n{dp.stderr}\n{dp.stdout}"
    assert (case_dir / "processor0" / "constant" / "polyMesh").is_dir()
    assert (case_dir / "processor1" / "constant" / "polyMesh").is_dir()


def test_low_ar_suite_enforces_pure_a4_80gsm_no_ballast() -> None:
    """All low-AR V&V airframes must conform to ISS-802 (80g/m^2, 0.0g ballast) and pass Tier 0."""
    from milcy.origami.adapter import OrigamiAdapter

    adapter = OrigamiAdapter()
    for cid, cfg, _sweeps in low_ar_suite():
        assert cfg.paper_gsm == pytest.approx(80.0), f"{cid}: expected paper_gsm=80.0"
        assert cfg.nose.nose_ballast_g == pytest.approx(0.0), f"{cid}: expected nose_ballast_g=0.0"
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        ok, reasons = adapter.validate_tier0(cand)
        assert ok, f"{cid} failed Tier 0: {reasons}"


def test_80gsm_uncut_live_cfd_verification_json_and_doc_parity() -> None:
    """Live OpenFOAM v1912 80gsm strict-uncut verification JSON must stay synchronized with doc §5.5."""
    import json
    import math

    repo_root = Path(__file__).resolve().parent.parent.parent
    json_path = repo_root / "docs" / "data" / "cfd_80gsm_uncut_verification.json"
    doc_path = repo_root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md"

    assert json_path.is_file(), f"Missing live CFD verification report: {json_path}"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    doc_text = doc_path.read_text(encoding="utf-8")

    # Provenance & 80gsm strict-uncut spec
    spec = data["provenance"]["spec"]
    assert spec["paper_gsm"] == pytest.approx(80.0)
    assert spec["nose_ballast_g"] == pytest.approx(0.0)
    assert spec["allow_elevon_slit"] is False
    assert data["provenance"]["solver"] == "simpleFoam"
    assert "kOmegaSSTLM" in data["provenance"]["turbulence_model"]
    assert len(data["provenance"]["mesh_resolution_caveat"]) > 40

    # All 4 live cases converged & finite
    cases = data["cases"]
    assert len(cases) == 4
    assert data["summary"]["n_cases"] == 4
    assert data["summary"]["n_converged"] == 4

    seen_pairs = set()
    for rec in cases:
        assert rec["paper_gsm"] == pytest.approx(80.0)
        assert rec["nose_ballast_g"] == pytest.approx(0.0)
        assert rec["allow_elevon_slit"] is False
        assert rec["tier0_passed"] is True
        assert rec["mesh"]["cells"] >= 40_000
        assert rec["cfd"]["converged"] is True
        for key in ("cl", "cd", "l_over_d", "cm_pitch"):
            assert math.isfinite(float(rec["cfd"][key]))
            assert math.isfinite(float(rec["vlm_calibrated"][key]))
        assert rec["cfd"]["yplus_avg"] is not None and float(rec["cfd"]["yplus_avg"]) > 0.0
        seen_pairs.add((rec["candidate_id"], float(rec["alpha_deg"])))

    assert seen_pairs == {
        ("ref_classic_dart", 4.0),
        ("ref_classic_dart", 8.0),
        ("ref_balanced_glider", 4.0),
        ("ref_balanced_glider", 8.0),
    }

    # Sign & monotonicity agreement for both airframes
    for cid in ("ref_classic_dart", "ref_balanced_glider"):
        chk = data["summary"]["sign_and_monotonicity"][cid]
        assert chk["cl_monotonic_agree"] is True
        assert chk["cm_slope_sign_agree"] is True

    # Doc §5.5 parity check
    assert "### 5.5" in doc_text
    assert "docs/data/cfd_80gsm_uncut_verification.json" in doc_text
    assert f"rmse_cl = {data['summary']['rmse_cl']:.4f}" in doc_text
    assert f"rmse_cd = {data['summary']['rmse_cd']:.4f}" in doc_text
    assert f"rmse_cm_pitch = {data['summary']['rmse_cm_pitch']:.4f}" in doc_text
    for rec in cases:
        assert f"{rec['mesh']['cells']:,}" in doc_text
        assert f"{rec['cfd']['cl']:.4f}" in doc_text
        assert f"{rec['cfd']['cd']:.4f}" in doc_text
    assert "y^+" in doc_text


def test_iss405_asme_gci_no_overflow_phase_b_warning_and_latex_parity() -> None:
    """ISS-405: compute_asme_gci avoids OverflowError, Phase B warning covers all mesh_ok=false cases, and LaTeX is valid."""
    import json
    import math
    from pathlib import Path
    from tools.run_openfoam_vv_suite import compute_asme_gci

    repo_root = Path(__file__).resolve().parents[2]
    vv = json.loads((repo_root / "docs" / "data" / "cfd_vv_report.json").read_text(encoding="utf-8"))
    n3 = vv["cases"]["grid_coarse"]["cells"]
    n2 = vv["cases"]["grid_medium"]["cells"]
    n1 = vv["cases"]["grid_fine"]["cells"]
    r32 = (n2 / n3) ** (1.0 / 3.0)
    r21 = (n1 / n2) ** (1.0 / 3.0)

    # Legacy 3-grid data (r21=1.1508) must not raise OverflowError; falls back to p_used=2.0, Fs=3.0
    for coeff in ("cl", "cd", "cm_pitch"):
        res = compute_asme_gci(
            vv["cases"]["grid_coarse"][coeff],
            vv["cases"]["grid_medium"][coeff],
            vv["cases"]["grid_fine"][coeff],
            r32,
            r21,
        )
        assert math.isfinite(float(res["gci_fine_pct"]))
        assert float(res["p_used"]) == 2.0
        assert float(res["Fs"]) == 3.0

    # Synthetic exact O(h^2) monotonic convergence still recovers p_obs ~= 2.0, Fs = 1.25
    h1, h2, h3 = 1.0, 1.5, 2.25
    res_exact = compute_asme_gci(1.0 + 0.1 * h3**2, 1.0 + 0.1 * h2**2, 1.0 + 0.1 * h1**2, 1.5, 1.5)
    assert res_exact["convergence_type"] == "monotonic"
    assert res_exact["p_obs"] is not None
    assert abs(float(res_exact["p_obs"]) - 2.0) < 1.0e-5
    assert float(res_exact["Fs"]) == 1.25

    # Phase B mesh_quality_warning must include every mesh_ok=false case (incl. a12_pimple_unsteady)
    pb = json.loads((repo_root / "docs" / "data" / "cfd_vv_phase_b_report.json").read_text(encoding="utf-8"))
    failed_cases = {k for k, v in pb["cases"].items() if not v.get("checkMesh", {}).get("mesh_ok", True)}
    warned_cases = set(pb.get("mesh_quality_warning", []))
    assert failed_cases.issubset(warned_cases), f"Missing mesh_quality_warning: {failed_cases - warned_cases}"
    assert "a12_pimple_unsteady" in warned_cases
    assert "reproducibility_note" in pb["provenance"]

    # PAPER_VERIFICATION_AND_LIMITATIONS.md L81 LaTeX fix
    doc = (repo_root / "docs" / "PAPER_VERIFICATION_AND_LIMITATIONS.md").read_text(encoding="utf-8")
    assert r"12^\\circ" not in doc
    assert r"$\alpha=12^\circ$" in doc
