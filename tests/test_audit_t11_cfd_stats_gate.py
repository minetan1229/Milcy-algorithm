"""Regression tests for T-11: LOAO-CV airframe grouping, NaN-safe Spearman, and OpenFOAM relative convergence gate."""

from pathlib import Path
from milcy.cfd.calibration import (
    CFDCalibrationPoint,
    _spearman_rank_corr,
    fit_parsimonious_cfd_calibration,
)
from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs


def test_spearman_rank_corr_handles_short_and_nan_inputs() -> None:
    assert _spearman_rank_corr([], []) == 0.0
    assert _spearman_rank_corr([1.0], [1.0]) == 0.0
    # With NaN pair filtered out, remaining 2 pairs (1,1) and (3,3) have correlation 1.0 (not 0.5)
    assert abs(_spearman_rank_corr([1.0, float("nan"), 3.0], [1.0, 2.0, 3.0]) - 1.0) < 1e-12
    assert _spearman_rank_corr([1.0, float("nan")], [1.0, 2.0]) == 0.0


def test_fit_parsimonious_uses_true_loao_cv_folds(monkeypatch) -> None:
    seen_k = []
    import milcy.cfd.calibration as cal

    orig_kfold = cal.evaluate_calibration_kfold

    def _spy_kfold(points, **kwargs):
        seen_k.append(kwargs.get("k_folds"))
        return orig_kfold(points, **kwargs)

    monkeypatch.setattr(cal, "evaluate_calibration_kfold", _spy_kfold)
    pts = [
        CFDCalibrationPoint(f"c{i}", 6.0, 8.0, 0.2, 0.03, -0.01, 0.2, 0.02, -0.01, 0.02, 0.8, 0.2)
        for i in range(7)
    ]
    fit_parsimonious_cfd_calibration(pts, _run_cv=True)
    assert seen_k == [7]


def test_openfoam_convergence_gate_rejects_high_relative_cd_std_and_drift(tmp_path: Path) -> None:
    # cd_mean=0.03, cd_std=0.005 -> rel_std=16.7% > 2% (old gate cd_std < 0.015 falsely accepted)
    p_osc = tmp_path / "forceCoeffs_osc.dat"
    lines = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(20):
        cd = 0.035 if i % 2 == 0 else 0.025
        lines.append(f"{i+1} {cd:.5f} 0.0 0.20 0.0 -0.01 0.0\n")
    p_osc.write_text("".join(lines), encoding="utf-8")
    assert parse_openfoam_force_coeffs(p_osc)["converged"] == 0.0

    # Clean converged case (< 0.5% rel std, no drift)
    p_ok = tmp_path / "forceCoeffs_ok.dat"
    lines_ok = ["# Time Cd Cs Cl CmRoll CmPitch CmYaw\n"]
    for i in range(20):
        cd = 0.03005 if i % 2 == 0 else 0.02995
        lines_ok.append(f"{i+1} {cd:.5f} 0.0 0.20 0.0 -0.01 0.0\n")
    p_ok.write_text("".join(lines_ok), encoding="utf-8")
    assert parse_openfoam_force_coeffs(p_ok)["converged"] == 1.0
