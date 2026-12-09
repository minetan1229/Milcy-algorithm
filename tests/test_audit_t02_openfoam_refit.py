"""Regression tests for T-02: OpenFOAM refit rejects geometry mismatch and supports 7-airframe suite."""

import json
from pathlib import Path
import pytest
from tools.calibrate_from_openfoam import _full_calibration_suite, refit_from_openfoam_report


def test_full_calibration_suite_has_7_airframes_21_cases() -> None:
    suite = _full_calibration_suite()
    assert len(suite) == 7
    assert sum(len(s[2]) for s in suite) == 21


def test_refit_from_openfoam_report_rejects_mismatched_legacy_geometry(tmp_path: Path) -> None:
    legacy_rep = Path("docs/data/openfoam_calibration_report.json")
    assert legacy_rep.is_file()
    out_rep = tmp_path / "out_report.json"
    with pytest.raises(ValueError, match="Geometry mismatch"):
        refit_from_openfoam_report(legacy_rep, output_report_path=out_rep, write_config=False)
    assert not out_rep.exists()


def test_refit_from_openfoam_report_accepts_consistent_7_airframe_cases(tmp_path: Path) -> None:
    # Build synthetic consistent report matching current HEAD geometries
    from milcy.aero.vlm import VLMSolver, extract_vlm_panels_from_faces
    from milcy.cfd.calibration import CFDCalibrationProfile
    from milcy.origami.adapter import OrigamiAdapter
    from tools.calibrate_from_openfoam import compute_raw_vlm_x_ac_rel

    adapter = OrigamiAdapter()
    raw_vlm = VLMSolver(
        device="cpu",
        calibration=CFDCalibrationProfile(
            low_ar_cl_alpha_blend=0.0, polhamus_kv=0.0, cd0_form_offset=0.0, cd0_layer_drag=0.0, oswald_efficiency_cap=0.95
        ),
    )
    cases = []
    for cid, cfg, sweeps in _full_calibration_suite():
        cand = adapter.compile_candidate(cfg, candidate_id=cid)
        g = cand.geometry
        s_ref = float(g.planform_area_m2 or g.wing_area_m2)
        c_ref = float(g.chord_m)
        b_ref = float(g.wingspan_m)
        ar = (b_ref * b_ref) / max(s_ref, 1.0e-4)
        panels = extract_vlm_panels_from_faces(cand._folded_cache[1].faces, elevon_deg=0.0, n_span=12, n_chord=6)
        aic, wmat = raw_vlm._build_aic(panels), raw_vlm._build_wake_matrix(panels)
        x_ac = compute_raw_vlm_x_ac_rel(raw_vlm, panels, aic, wmat, 8.0, g.cg_m, s_ref, c_ref, b_ref)
        for spd, alp in sweeps:
            v_cl, v_cdi, v_cm, _, _ = raw_vlm.solve_alpha(panels, aic, alp, spd, g.cg_m, s_ref, c_ref, ref_span_m=b_ref, wake_mat=wmat)
            cases.append(
                {
                    "candidate_id": cid,
                    "ar": round(ar, 3),
                    "speed_mps": spd,
                    "alpha_deg": alp,
                    "vlm_x_ac_rel": round(x_ac, 6),
                    "cfd_cl": float(v_cl),
                    "cfd_cd": float(0.025 + v_cdi),
                    "cfd_cm": float(v_cm),
                    "converged": True,
                }
            )
    rep_in = tmp_path / "in_rep.json"
    rep_out = tmp_path / "out_rep.json"
    rep_in.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    out = refit_from_openfoam_report(rep_in, output_report_path=rep_out, write_config=False)
    assert out["total_cfd_cases"] == 21
