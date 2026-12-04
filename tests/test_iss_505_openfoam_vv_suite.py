"""Unit tests for ISS-505: multi-core OpenFOAM V&V and low-AR calibration suite runner."""

from __future__ import annotations

import math
from pathlib import Path

from milcy.origami.adapter import OrigamiAdapter
from tools.run_openfoam_vv_suite import compute_asme_gci, low_ar_suite, run_suite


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


def test_dry_run_all_tasks_np16_generates_dicts(tmp_path: Path) -> None:
    """--dry-run --tasks all --np 16 must generate all case dicts including Scotch decomposeParDict."""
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
    assert set(summary["results"].keys()) == {"yplus", "gci", "pimple", "low_ar"}

    # 1. yplus case: enhanced layer settings + decomposeParDict(16)
    yplus_dir = work_dir / "yplus" / "grid_yplus_refined"
    shm_yplus = (yplus_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "featureAngle 120;" in shm_yplus
    assert "minThickness 5e-06;" in shm_yplus
    assert "maxThicknessToMedialRatio 0.5;" in shm_yplus
    assert "nSurfaceLayers 14;" in shm_yplus
    assert "level (6 7);" in shm_yplus
    decomp_yplus = (yplus_dir / "system" / "decomposeParDict").read_text(encoding="utf-8")
    assert "numberOfSubdomains 16;" in decomp_yplus
    assert "method          scotch;" in decomp_yplus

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
