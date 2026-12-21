"""Tests for Issue #87 strict OpenFOAM V&V options: compensated domain, isotropic GCI, edge refinement, dynamicMeshDict Cm_q."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from milcy.cfd.openfoam_case import generate_openfoam_case
from tools.eval_forced_pitch_cmq import (
    generate_strict_iss87_case_suite,
    identify_cmq_from_pitch_time_series,
    parse_forced_pitch_coefficient_dat,
)


def _write_dummy_stl(path: Path) -> Path:
    path.write_text(
        "solid dummy\n"
        "  facet normal 0 1 0\n"
        "    outer loop\n"
        "      vertex 0 0 0\n"
        "      vertex 0.2 0 0\n"
        "      vertex 0 0 0.1\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid dummy\n",
        encoding="utf-8",
    )
    return path


def test_default_openfoam_case_backward_compatible(tmp_path: Path) -> None:
    stl = _write_dummy_stl(tmp_path / "plane.stl")
    cdir = generate_openfoam_case(stl, tmp_path / "case_default")
    assert not (cdir / "constant" / "dynamicMeshDict").exists()
    assert "(48 32 32)" in (cdir / "system" / "blockMeshDict").read_text(encoding="utf-8")
    assert "noSlip;" in (cdir / "0" / "U").read_text(encoding="utf-8")
    assert "moveMeshOuterCorrectors" not in (cdir / "system" / "fvSolution").read_text(encoding="utf-8")


def test_compensated_domain_scale_and_isotropic_block_mesh_and_edge_level(tmp_path: Path) -> None:
    stl = _write_dummy_stl(tmp_path / "plane.stl")
    c_comp = generate_openfoam_case(
        stl,
        tmp_path / "case_dom2x_comp",
        domain_scale=2.0,
        compensate_block_mesh=True,
        edge_refinement_level=7,
        surface_refinement_level=6,
    )
    assert "(96 64 64)" in (c_comp / "system" / "blockMeshDict").read_text(encoding="utf-8")
    snappy = (c_comp / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "level 7;" in snappy
    assert "level (5 6);" in snappy

    c_uncomp = generate_openfoam_case(
        stl,
        tmp_path / "case_dom2x_uncomp",
        domain_scale=2.0,
        compensate_block_mesh=False,
    )
    assert "(48 32 32)" in (c_uncomp / "system" / "blockMeshDict").read_text(encoding="utf-8")

    c_gci = generate_openfoam_case(stl, tmp_path / "case_gci130", block_mesh_scale=1.3)
    assert "(62 42 42)" in (c_gci / "system" / "blockMeshDict").read_text(encoding="utf-8")


def test_turbulence_intensity_updates_k_and_rethetat(tmp_path: Path) -> None:
    stl = _write_dummy_stl(tmp_path / "plane.stl")
    c1 = generate_openfoam_case(stl, tmp_path / "ti_01", turbulence_model="kOmegaSSTLM", turbulence_intensity=0.005)
    c2 = generate_openfoam_case(stl, tmp_path / "ti_03", turbulence_model="kOmegaSSTLM", turbulence_intensity=0.03)
    assert (c1 / "0" / "k").read_text(encoding="utf-8") != (c2 / "0" / "k").read_text(encoding="utf-8")
    assert (c1 / "0" / "ReThetat").read_text(encoding="utf-8") != (c2 / "0" / "ReThetat").read_text(encoding="utf-8")


def test_forced_pitch_dynamic_mesh_generation_and_validation(tmp_path: Path) -> None:
    stl = _write_dummy_stl(tmp_path / "plane.stl")
    with pytest.raises(ValueError, match="pimpleFoam"):
        generate_openfoam_case(stl, tmp_path / "bad", solver="simpleFoam", forced_pitch_amplitude_deg=2.0)

    cdir = generate_openfoam_case(
        stl,
        tmp_path / "dyn_pitch",
        solver="pimpleFoam",
        forced_pitch_amplitude_deg=2.5,
        forced_pitch_freq_hz=3.0,
        cg_m=(0.05, 0.0, 0.0),
    )
    dmd = (cdir / "constant" / "dynamicMeshDict").read_text(encoding="utf-8")
    assert "dynamicMotionSolverFvMesh" in dmd
    assert "oscillatingRotatingMotion" in dmd
    assert "origin      (0.050000 0.000000 0.000000);" in dmd
    assert "movingWallVelocity;" in (cdir / "0" / "U").read_text(encoding="utf-8")
    fvs = (cdir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "moveMeshOuterCorrectors yes;" in fvs
    assert "correctPhi       yes;" in fvs


def test_identify_cmq_harmonic_extraction_and_dat_parser(tmp_path: Path) -> None:
    amp_deg = 2.0
    freq_hz = 2.5
    speed_mps = 8.0
    chord_m = 0.25
    omega = 2.0 * math.pi * freq_hz
    amp_rad = math.radians(amp_deg)
    k_red = omega * chord_m / (2.0 * speed_mps)

    true_cm0 = 0.018
    true_cma = -0.42
    true_cmq_tot = -1.15

    # Non-uniform timestamps mimicking adaptive pimpleFoam
    t = np.linspace(0.0, 1.2, 601)
    t_jit = t + 1e-4 * np.sin(17.0 * t)
    cm = true_cm0 + true_cma * amp_rad * np.sin(omega * t_jit) + true_cmq_tot * (amp_rad * k_red) * np.cos(omega * t_jit)

    res = identify_cmq_from_pitch_time_series(
        t_jit,
        cm,
        amplitude_deg=amp_deg,
        freq_hz=freq_hz,
        speed_mps=speed_mps,
        ref_chord_m=chord_m,
        discard_cycles=1.0,
    )
    assert math.isclose(res["cm0"], true_cm0, abs_tol=1e-6)
    assert math.isclose(res["cm_alpha_per_rad"], true_cma, abs_tol=1e-6)
    assert math.isclose(res["cm_q_plus_cm_alpha_dot"], true_cmq_tot, abs_tol=1e-6)
    assert res["fit_r2"] > 0.999999

    # Also test OpenFOAM coefficient.dat parser (consistent +1.0 pitchAxis=(0 0 1) nose-up sign)
    dat = tmp_path / "coefficient.dat"
    lines = ["# Time Cd Cl CmPitch"]
    for ti, cmi in zip(t_jit, cm):
        lines.append(f"{ti:.6f} 0.03 0.15 {cmi:.8f}")
    dat.write_text("\n".join(lines) + "\n", encoding="utf-8")
    parsed = parse_forced_pitch_coefficient_dat(
        dat,
        amplitude_deg=amp_deg,
        freq_hz=freq_hz,
        speed_mps=speed_mps,
        ref_chord_m=chord_m,
        discard_cycles=1.0,
    )
    assert math.isclose(parsed["cm_q_plus_cm_alpha_dot"], true_cmq_tot, abs_tol=1e-5)


def test_generate_strict_iss87_case_suite(tmp_path: Path) -> None:
    stl = _write_dummy_stl(tmp_path / "plane.stl")
    out = generate_strict_iss87_case_suite(stl, tmp_path / "suite")
    assert len(out) == 15  # 3 GCI + 1 dom2x + 4 Tu + 6 stall pimple + 1 forced_pitch
    assert (Path(out["forced_pitch_cmq"]) / "constant" / "dynamicMeshDict").exists()
    assert "(96 64 64)" in (Path(out["domain_2x_compensated"]) / "system" / "blockMeshDict").read_text(encoding="utf-8")
    assert "pimpleFoam" in (Path(out["stall_pimple_a20"]) / "system" / "controlDict").read_text(encoding="utf-8")
