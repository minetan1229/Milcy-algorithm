"""Regression tests for non-tradeoff P0/P1 defects identified in conference peer review."""

from __future__ import annotations

from pathlib import Path



def test_qa01_stl_export_separates_axis_aligned_coplanar_faces(tmp_path: Path) -> None:
    """[QA-01 / P-01] Axis-aligned coplanar faces (e.g., horizontal dihedral=0 wings) must be offset-separated."""
    from milcy.cfd.stl_export import export_faces_to_stl

    class _DummyFace:
        def __init__(self, poly3d: list[list[float]], group: str) -> None:
            self.poly3d = poly3d
            self.group = group

    f1 = _DummyFace([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.0, 0.1], [0.0, 0.0, 0.1]], "wing_l")
    f2 = _DummyFace([[0.02, 0.0, 0.02], [0.08, 0.0, 0.02], [0.08, 0.0, 0.08], [0.02, 0.0, 0.08]], "flap_l")
    out = tmp_path / "coplanar.stl"
    export_faces_to_stl([f1, f2], out, thickness_m=0.0008, nose_thickness_m=None)
    ys = sorted(
        {
            round(float(line.split()[2]) * 1000.0, 4)
            for line in out.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("vertex ")
        }
    )
    # Two separated layers of thickness 0.8 mm must yield 4 distinct y planes, not 2 overlapping planes.
    assert len(ys) == 4, f"Coplanar faces overlapped without separation: unique y (mm) = {ys}"


def test_qa02_spearman_rejects_nan_and_calibration_filters_nonfinite_points() -> None:
    """[QA-02 / F-02] _spearman_rank_corr must not fabricate rho=1.0 on NaN and fitters must handle NaN points."""
    import dataclasses
    import math
    from milcy.cfd.calibration import (
        CFDCalibrationPoint,
        _spearman_rank_corr,
        fit_calibration_from_cfd_dataset,
        fit_parsimonious_cfd_calibration,
    )

    rho_nan = _spearman_rank_corr([1.0, 2.0, float("nan")], [1.0, 2.0, 3.0])
    assert math.isnan(rho_nan), f"Expected NaN for NaN-contaminated Spearman input, got {rho_nan}"

    pt = CFDCalibrationPoint(
        candidate_id="c1", ar=1.0, speed_mps=8.0, alpha_deg=6.0,
        vlm_cl=0.20, vlm_cd=0.03, vlm_cm=-0.01,
        cfd_cl=0.22, cfd_cd=0.035, cfd_cm=-0.012,
        reynolds=30000.0, layer_count=4, nose_thickness_m=0.001, ref_chord_m=0.1,
        vlm_cd0=0.015, vlm_cdi=0.015,
    )
    pts = [
        pt,
        dataclasses.replace(pt, candidate_id="c2", alpha_deg=8.0, vlm_cl=0.28, cfd_cl=0.30, cfd_cd=0.045),
        dataclasses.replace(pt, candidate_id="c_bad", cfd_cl=float("nan")),
    ]
    prof1, met1 = fit_calibration_from_cfd_dataset(pts, _run_cv=False)
    prof2, met2 = fit_parsimonious_cfd_calibration(pts, _run_cv=False)
    assert math.isfinite(prof1.polhamus_kv) and math.isfinite(met1["cl_rmse"]) and met1["count"] == 2.0
    assert math.isfinite(prof2.polhamus_kv) and math.isfinite(met2["cl_rmse"]) and met2["count"] == 2.0
