"""Regression tests for T-07 (FEY-01): OpenFOAM forceCoeffs parser must reject late NaN/Inf blowup."""

from __future__ import annotations

from pathlib import Path

import pytest

from milcy.cfd.openfoam_case import parse_openfoam_force_coeffs


@pytest.mark.parametrize("bad_token", ["nan", "inf", "-inf"])
def test_t07_late_nonfinite_blowup_marks_not_converged(tmp_path: Path, bad_token: str) -> None:
    """Stable early iterations followed by late NaN/Inf divergence must yield converged == 0.0."""
    rows = [f"{t} 0.03 0.0 0.2 0.0 -0.01 0.0" for t in range(1, 21)]
    rows += [f"{t} {bad_token} 0.0 {bad_token} 0.0 {bad_token} 0.0" for t in range(21, 31)]
    dat = tmp_path / f"late_blowup_{bad_token}.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n" + "\n".join(rows) + "\n", encoding="utf-8")

    parsed = parse_openfoam_force_coeffs(dat)
    assert parsed["converged"] == 0.0


def test_t07_single_final_nan_row_marks_not_converged(tmp_path: Path) -> None:
    """Even a single NaN row at the end of the run must prevent converged == 1.0."""
    rows = [f"{t} 0.03 0.0 0.2 0.0 -0.01 0.0" for t in range(1, 25)]
    rows.append("25 0.03 0.0 0.2 0.0 nan 0.0")
    dat = tmp_path / "single_tail_nan.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n" + "\n".join(rows) + "\n", encoding="utf-8")

    parsed = parse_openfoam_force_coeffs(dat)
    assert parsed["converged"] == 0.0


def test_t07_oscillating_cm_pitch_marks_not_converged(tmp_path: Path) -> None:
    """Wildly oscillating CmPitch in the tail must not be marked converged even if Cd/Cl are flat."""
    rows = [
        f"{t} 0.03 0.0 0.2 0.0 {0.10 if t % 2 == 0 else -0.10} 0.0"
        for t in range(1, 21)
    ]
    dat = tmp_path / "cm_pitch_osc.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n" + "\n".join(rows) + "\n", encoding="utf-8")

    parsed = parse_openfoam_force_coeffs(dat)
    assert parsed["converged"] == 0.0


def test_t07_clean_converged_run_still_passes(tmp_path: Path) -> None:
    """Clean finite converged runs must remain converged == 1.0 with unchanged averages."""
    rows = [f"{t} 0.03 0.0 0.2 0.0 -0.01 0.0" for t in range(1, 21)]
    dat = tmp_path / "clean_converged.dat"
    dat.write_text("# Time Cd Cs Cl CmRoll CmPitch CmYaw\n" + "\n".join(rows) + "\n", encoding="utf-8")

    parsed = parse_openfoam_force_coeffs(dat)
    assert parsed["converged"] == 1.0
    assert abs(parsed["cd"] - 0.03) < 1e-12
    assert abs(parsed["cl"] - 0.20) < 1e-12
    assert abs(parsed["cm_pitch"] - (-0.01)) < 1e-12
