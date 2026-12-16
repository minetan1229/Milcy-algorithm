"""Tests for Issue #87 [4-5] OpenFOAM-12 dictionary compatibility and [2-1]/[2-2] unsteady pimpleFoam presets."""

from __future__ import annotations

from pathlib import Path

import pytest

from milcy.cfd.openfoam_case import generate_openfoam_case
from tools.eval_forced_pitch_cmq import generate_strict_iss87_case_suite


def _make_dummy_stl(tmp_path: Path) -> Path:
    stl = tmp_path / "dummy.stl"
    stl.write_text(
        """solid wing
  facet normal 0 1 0
    outer loop
      vertex 0 0 0
      vertex 0.25 0 0
      vertex 0 0 0.15
    endloop
  endfacet
endsolid wing
""",
        encoding="utf-8",
    )
    return stl


def test_foundation12_dictionaries_and_allrun(tmp_path: Path) -> None:
    """openfoam_flavor='foundation12' must emit OF12-native dicts and conservative relaxation."""
    stl = _make_dummy_stl(tmp_path)
    cdir = generate_openfoam_case(
        stl_path=stl,
        case_dir=tmp_path / "of12_case",
        speed_mps=8.0,
        alpha_deg=6.0,
        solver="simpleFoam",
        turbulence_model="kOmegaSSTLM",
        openfoam_flavor="foundation12",
    )
    assert (cdir / "constant" / "physicalProperties").exists()
    assert not (cdir / "constant" / "transportProperties").exists()
    assert (cdir / "constant" / "momentumTransport").exists()
    assert not (cdir / "constant" / "turbulenceProperties").exists()
    assert (cdir / "system" / "surfaceFeaturesDict").exists()
    assert not (cdir / "system" / "surfaceFeatureExtractDict").exists()

    snappy = (cdir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert 'file "airframe.stl";' in snappy
    assert "type box;" in snappy

    ctrl = (cdir / "system" / "controlDict").read_text(encoding="utf-8")
    assert "application     foamRun;" in ctrl
    assert "solver          incompressibleFluid;" in ctrl

    fvs = (cdir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "nNonOrthogonalCorrectors 2;" in fvs
    assert "fields { p 0.2; }" in fvs
    assert "U               0.5;" in fvs

    allrun = (cdir / "Allrun").read_text(encoding="utf-8")
    assert "surfaceFeatures\n" in allrun
    assert "foamRun -solver incompressibleFluid" in allrun


def test_pimple_wall_function_preset_and_cfl_controls(tmp_path: Path) -> None:
    """Wall-function unsteady preset disables prism addLayers and relaxes maxCo/maxDeltaT."""
    stl = _make_dummy_stl(tmp_path)
    cases = generate_strict_iss87_case_suite(
        stl_path=stl,
        output_root=tmp_path / "suite_wf",
        openfoam_flavor="foundation12",
        unsteady_preset="wall-function",
    )
    assert len(cases) == 15

    # Steady GCI case keeps low-Re kOmegaSSTLM + 10 layers
    gci_dir = Path(cases["gci_r100"])
    assert "addLayers       true;" in (gci_dir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "kOmegaSSTLM" in (gci_dir / "constant" / "momentumTransport").read_text(encoding="utf-8")

    # Unsteady stall & forced-pitch cases use wall-function kOmegaSST, addLayers false, relaxed CFL
    for key in ("stall_pimple_a18", "forced_pitch_cmq"):
        udir = Path(cases[key])
        assert "addLayers       false;" in (udir / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
        assert "model        kOmegaSST;" in (udir / "constant" / "momentumTransport").read_text(encoding="utf-8")
        ctrl = (udir / "system" / "controlDict").read_text(encoding="utf-8")
        assert "maxCo           4.0;" in ctrl
        assert "maxDeltaT       0.002;" in ctrl


def test_invalid_flavor_or_cfl_rejected(tmp_path: Path) -> None:
    stl = _make_dummy_stl(tmp_path)
    with pytest.raises(ValueError, match="openfoam_flavor"):
        generate_openfoam_case(stl_path=stl, case_dir=tmp_path / "bad1", openfoam_flavor="unknown")
    with pytest.raises(ValueError, match="max_co"):
        generate_openfoam_case(stl_path=stl, case_dir=tmp_path / "bad2", max_co=0.0)
    with pytest.raises(ValueError, match="max_delta_t"):
        generate_openfoam_case(stl_path=stl, case_dir=tmp_path / "bad3", max_delta_t=-1.0)


def test_forced_pitch_amplitude_degrees_and_pcorr_in_fvsolution(tmp_path: Path) -> None:
    """oscillatingRotatingMotion must receive amplitude in degrees and fvSolution must include pcorr/pcorrFinal."""
    stl = _make_dummy_stl(tmp_path)
    cdir = generate_openfoam_case(
        stl_path=stl,
        case_dir=tmp_path / "forced_pitch_deg",
        solver="pimpleFoam",
        forced_pitch_amplitude_deg=2.0,
        forced_pitch_freq_hz=2.0,
        n_surface_layers=0,
    )
    dmd = (cdir / "constant" / "dynamicMeshDict").read_text(encoding="utf-8")
    assert "amplitude   (0 0 2.000000);" in dmd
    fvs = (cdir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "pcorr" in fvs
    assert "pcorrFinal" in fvs

    # Static case should not emit pcorr
    sdir = generate_openfoam_case(stl_path=stl, case_dir=tmp_path / "static_case", solver="simpleFoam")
    assert "pcorr" not in (sdir / "system" / "fvSolution").read_text(encoding="utf-8")
