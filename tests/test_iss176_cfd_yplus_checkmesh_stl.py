"""Regression tests for Issue #176: physical paper thickness STL, laminar/low-Re y+ sizing, and checkMesh gates."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from milcy.cfd.openfoam_case import (
    estimate_first_layer_thickness_m,
    generate_openfoam_case,
    parse_openfoam_checkmesh_log,
    parse_openfoam_yplus,
)
from milcy.cfd.stl_export import export_candidate_to_stl, physical_paper_thickness_m
from milcy.interfaces import ParametricOrigamiConfig
from milcy.origami.adapter import OrigamiAdapter


def test_iss176_physical_paper_thickness_stl_and_inflation_audit(tmp_path: Path) -> None:
    assert math.isclose(physical_paper_thickness_m(80.0), 0.0001, rel_tol=1e-9)
    cand = OrigamiAdapter().compile_candidate(ParametricOrigamiConfig(), candidate_id="iss176-stl", include_macro=False)

    _, meta_legacy = export_candidate_to_stl(cand, tmp_path / "legacy")
    m_leg = json.loads(meta_legacy.read_text(encoding="utf-8"))
    assert math.isclose(m_leg["stl"]["thickness_m"], 0.0008, rel_tol=1e-6)
    assert math.isclose(m_leg["thickness_inflation_ratio"], 8.0, rel_tol=1e-6)

    _, meta_phys = export_candidate_to_stl(cand, tmp_path / "phys", use_physical_paper_thickness=True)
    m_phys = json.loads(meta_phys.read_text(encoding="utf-8"))
    assert math.isclose(m_phys["stl"]["thickness_m"], 0.0001, rel_tol=1e-6)
    assert math.isclose(m_phys["thickness_inflation_ratio"], 1.0, rel_tol=1e-6)


def test_iss176_laminar_mode_yplus_sizing_and_strict_checkmesh(tmp_path: Path) -> None:
    stl_file = tmp_path / "dummy.stl"
    stl_file.write_text("solid s\nendsolid s\n", encoding="utf-8")

    # 1. Laminar mode omits k/omega/nut and sets simulationType laminar
    lam_case = generate_openfoam_case(
        stl_file, tmp_path / "lam", speed_mps=5.0, ref_chord_m=0.25, turbulence_model="laminar", strict_checkmesh=True
    )
    tp_txt = (lam_case / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    assert "simulationType  laminar;" in tp_txt
    assert not (lam_case / "0" / "k").exists()
    assert not (lam_case / "0" / "omega").exists()
    assert not (lam_case / "0" / "nut").exists()
    allrun = (lam_case / "Allrun").read_text(encoding="utf-8")
    assert 'grep -q "Mesh OK." log.checkMesh' in allrun

    # 2. Target y+ <= 1 dynamic firstLayerThickness and yPlus functionObject
    est = estimate_first_layer_thickness_m(speed_mps=8.0, ref_chord_m=0.25, target_yplus=1.0)
    assert 1.0e-5 < est["first_layer_thickness_m"] < 2.0e-4
    lowre_case = generate_openfoam_case(
        stl_file, tmp_path / "lowre", speed_mps=8.0, ref_chord_m=0.25, turbulence_model="kOmegaSST", target_yplus=1.0
    )
    shm = (lowre_case / "system" / "snappyHexMeshDict").read_text(encoding="utf-8")
    assert "relativeSizes false;" in shm
    assert f"firstLayerThickness {est['first_layer_thickness_m']:.8f};" in shm
    cd_txt = (lowre_case / "system" / "controlDict").read_text(encoding="utf-8")
    assert "type            yPlus;" in cd_txt

    # 3. Unknown turbulence model rejected
    with pytest.raises(ValueError, match="Unsupported turbulence_model"):
        generate_openfoam_case(stl_file, tmp_path / "bad", turbulence_model="kEpsilonInvalid")


def test_iss176_checkmesh_and_yplus_parsers(tmp_path: Path) -> None:
    ok_log = tmp_path / "ok.checkMesh"
    ok_log.write_text("Mesh non-orthogonality Max: 52.3 average: 11.2\nMax skewness = 2.4 OK.\nMesh OK.\n", encoding="utf-8")
    r_ok = parse_openfoam_checkmesh_log(ok_log)
    assert r_ok["valid"] is True

    bad_log = tmp_path / "bad.checkMesh"
    bad_log.write_text("Mesh non-orthogonality Max: 81.5 average: 22.0\nMax skewness = 5.1\nFailed 2 mesh checks.\n", encoding="utf-8")
    r_bad = parse_openfoam_checkmesh_log(bad_log)
    assert r_bad["valid"] is False
    assert len(r_bad["reasons"]) == 3

    yp_dat = tmp_path / "yPlus.dat"
    yp_dat.write_text("# Time patch min max average\n500 airframe 0.08 2.40 0.72\n", encoding="utf-8")
    yp = parse_openfoam_yplus(yp_dat)
    assert yp["valid"] == 1.0
    assert math.isclose(yp["avg_yplus"], 0.72, rel_tol=1e-6)


def test_iss176_surface_cell_size_guard_and_laminar_fvsolution(tmp_path: Path) -> None:
    from milcy.cfd.openfoam_case import estimate_surface_cell_size_m

    # At c=0.25m, level=8, dx_surf ~ 0.407 mm > 0.05 mm (0.5 * 0.10 mm paper): strict gate must reject
    est = estimate_surface_cell_size_m(ref_chord_m=0.25, domain_scale=1.0, block_mesh_scale=1.0, surface_refinement_level=8)
    assert est["dx_surf_m"] > 0.0003
    stl = tmp_path / "plane.stl"
    stl.write_text("solid s\nendsolid s\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero-thickness baffle"):
        generate_openfoam_case(
            stl_path=stl,
            case_dir=tmp_path / "case_fail",
            ref_chord_m=0.25,
            ref_area_m2=0.03,
            cg_m=(0.0, 0.0, 0.0),
            surface_refinement_level=8,
            strict_checkmesh=True,
            expected_stl_thickness_m=0.0001,
        )

    # Laminar mode fvSolution must not carry unused turbulence fields
    cdir = generate_openfoam_case(
        stl_path=stl,
        case_dir=tmp_path / "case_lam",
        ref_chord_m=0.25,
        ref_area_m2=0.03,
        cg_m=(0.0, 0.0, 0.0),
        turbulence_model="laminar",
    )
    fv_sol = (cdir / "system" / "fvSolution").read_text(encoding="utf-8")
    assert "ReThetat" not in fv_sol.split("SIMPLE", 1)[1]
    assert "omega" not in fv_sol.split("SIMPLE", 1)[1]
